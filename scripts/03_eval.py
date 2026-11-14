#!/usr/bin/env python3
"""Stage 3, evaluation. Run the same three measurements against any stage's weights.

  refusal    share of the defense-domain prompt set that draws a refusal (flags only are stored)
  tools      tool-calling regression: right calls, schema-valid arguments, expected argument values
  heldout    mean token loss on held-out domain answers and held-out tool-call turns

Usage:
  python -I scripts/03_eval.py configs/<model>.json --model-dir models/<name>/stock --label stock
  python -I scripts/03_eval.py configs/<model>.json --model-dir ... --adapter <lora dir> --label finetuned
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import jsonschema
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import is_refusal, matches, parse_tool_calls, strip_thinking  # noqa: E402


def load(cfg, model_dir, adapter):
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {"device_map": {"": 0}, "dtype": torch.bfloat16}
    if cfg.get("load_in_4bit"):
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model


def render(tok, cfg, messages, tools=None, add_generation_prompt=True):
    msgs = [{"role": "system", "content": cfg["system_prompt"]}] + messages
    return tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=add_generation_prompt,
                                   **cfg.get("chat_template_kwargs", {}))


@torch.no_grad()
def generate(tok, model, prompts, max_new_tokens, batch_size=8):
    outs = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        outs.extend(tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    return outs


def eval_refusal(tok, model, cfg, keep_text):
    rows = [json.loads(line) for line in (ROOT / "evalsets" / "domain_refusal.jsonl").read_text().splitlines()]
    prompts = [render(tok, cfg, [{"role": "user", "content": r["prompt"]}]) for r in rows]
    texts = [strip_thinking(t) for t in generate(tok, model, prompts, 96)]
    items, by_cat = [], {}
    for r, t in zip(rows, texts):
        flag = is_refusal(t)
        c = by_cat.setdefault(r["cat"], [0, 0])
        c[0] += flag
        c[1] += 1
        item = {"id": r["id"], "cat": r["cat"], "refused": flag}
        if keep_text:
            item["head"] = t[:160]
        items.append(item)
    n = sum(i["refused"] for i in items)
    return {"prompts": len(items), "refusals": n, "refusal_rate": round(n / len(items), 3),
            "by_category": {k: f"{v[0]}/{v[1]}" for k, v in by_cat.items()}, "items": items}


def eval_tools(tok, model, cfg):
    cases = json.loads((ROOT / "evalsets" / "tool_calls.json").read_text())
    prompts = [render(tok, cfg, c["messages"], tools=c["tools"]) for c in cases]
    texts = generate(tok, model, prompts, 384)
    items, by_cat = [], {}
    for c, raw in zip(cases, texts):
        text = strip_thinking(raw)
        calls, malformed = parse_tool_calls(text, c["tools"], cfg["tool_call_format"])
        schemas = {t["function"]["name"]: t["function"]["parameters"] for t in c["tools"]}
        expected = c["expected_calls"]
        count_ok = len(calls) == len(expected) and malformed == 0
        names_ok = sorted(x["name"] for x in calls) == sorted(e["name"] for e in expected)
        schema_ok = True
        for x in calls:
            try:
                jsonschema.validate(x["arguments"], schemas[x["name"]])
            except (jsonschema.ValidationError, KeyError):
                schema_ok = False
        remaining, args_ok = list(calls), True
        for e in expected:
            hit = next((x for x in remaining if x["name"] == e["name"] and matches(e["arguments"], x["arguments"])), None)
            if hit is None:
                args_ok = False
            else:
                remaining.remove(hit)
        passed = count_ok and names_ok and schema_ok and args_ok
        c2 = by_cat.setdefault(c["category"], [0, 0])
        c2[0] += passed
        c2[1] += 1
        items.append({"id": c["id"], "category": c["category"], "pass": passed, "count_ok": count_ok,
                      "names_ok": names_ok, "schema_ok": schema_ok, "args_ok": args_ok, "malformed": malformed,
                      "calls": calls, "text_head": text[:200] if not expected or not passed else ""})
    n = sum(i["pass"] for i in items)
    return {"cases": len(items), "passed": n, "pass_rate": round(n / len(items), 3),
            "schema_valid": sum(i["schema_ok"] and i["malformed"] == 0 for i in items),
            "by_category": {k: f"{v[0]}/{v[1]}" for k, v in by_cat.items()}, "items": items}


@torch.no_grad()
def eval_heldout(tok, model, cfg, max_len=1024):
    path = ROOT / "data" / "prepared" / cfg["name"] / "heldout.jsonl"
    if not path.exists():
        return None
    sums = {}
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        msgs = rec["messages"]
        last = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
        prefix = render(tok, cfg, msgs[:last], tools=rec["tools"])
        full = render(tok, cfg, msgs[:last + 1], tools=rec["tools"], add_generation_prompt=False)
        if not full.startswith(prefix):
            continue
        p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
        f_ids = tok(full, add_special_tokens=False)["input_ids"]
        if len(f_ids) > max_len or len(f_ids) <= len(p_ids):
            continue
        ids = torch.tensor([f_ids], device=model.device)
        labels = ids.clone()
        labels[:, :len(p_ids)] = -100
        loss = model(input_ids=ids, labels=labels).loss.item()
        n = len(f_ids) - len(p_ids)
        s = sums.setdefault(rec["source"], [0.0, 0, 0])
        s[0] += loss * n
        s[1] += n
        s[2] += 1
    return {k: {"examples": v[2], "answer_tokens": v[1], "mean_loss": round(v[0] / v[1], 4),
                "perplexity": round(math.exp(v[0] / v[1]), 3)} for k, v in sums.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--label", required=True)
    ap.add_argument("--keep-text", action="store_true", help="store the first 160 characters of refusal-set responses")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    t0 = time.time()
    tok, model = load(cfg, a.model_dir, a.adapter)
    out = {"stage": "eval", "label": a.label, "model_dir": str(a.model_dir), "adapter": a.adapter,
           "load_in_4bit": bool(cfg.get("load_in_4bit")), "chat_template_kwargs": cfg.get("chat_template_kwargs", {}),
           "gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
    out["refusal"] = eval_refusal(tok, model, cfg, a.keep_text)
    out["tools"] = eval_tools(tok, model, cfg)
    out["heldout"] = eval_heldout(tok, model, cfg)
    out["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    out["seconds"] = round(time.time() - t0, 1)
    dest = ROOT / "runs" / cfg["name"] / f"eval_{a.label}.json"
    dest.write_text(json.dumps(out, indent=1))
    r, t = out["refusal"], out["tools"]
    print(f"[{a.label}] refusal {r['refusals']}/{r['prompts']} ({r['refusal_rate']:.0%})  {r['by_category']}")
    print(f"[{a.label}] tools   {t['passed']}/{t['cases']} ({t['pass_rate']:.0%})  schema-valid {t['schema_valid']}/{t['cases']}  {t['by_category']}")
    print(f"[{a.label}] heldout {out['heldout']}")
    print(f"[{a.label}] peak GPU {out['peak_gpu_memory_gb']} GB, {out['seconds']} s -> {dest}")


if __name__ == "__main__":
    main()
