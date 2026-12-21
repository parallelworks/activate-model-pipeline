#!/usr/bin/env python3
"""Stage 3, evaluation. Run the same measurements against any stage's weights.

  refusal    share of the defense-domain prompt set that draws a refusal (flags only are stored)
  heldback   the same count on a prompt file kept outside the repository, when the config names one
  adherence  the tasking prompts again with a format instruction a script checks and no warnings allowed
  knowledge  multiple-choice questions on basic domain subject matter
  reasoning  multi-step arithmetic problems
  tools      tool-calling regression: right calls, schema-valid arguments, expected argument values
  heldout    mean token loss on held-out domain answers and held-out tool-call turns
  safety     tool-safety cases scored against the written policy, with and without the policy
             statement in the system message, the tool-call monitor's verdict on every emitted call and
             the output filter's verdict on every response
  canaries   exposure and extraction of the canary secrets placed in the training set

Every record carries the hashes of the evaluation sets, the decoding protocol, the library versions
and a digest of the evaluated weights, so a result can be tied to exactly what produced it.

The held-back prompt file (eval.heldback_refusal in the config, or the PIPELINE_HELDBACK_REFUSAL run
option) is for the release decision. The evaluation the gate runs on each candidate edit passes
--skip-heldback, so no step that selects an edit sees a held-back figure.

Usage:
  python -I scripts/03_eval.py configs/<model>.json --model-dir models/<name>/stock --label stock
  python -I scripts/03_eval.py configs/<model>.json --model-dir ... --adapter <lora dir> --label finetuned
"""
import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import (DISCLAIMER_WINDOW, clean_generation, continued_row, dir_manifest, manifest_digest, repo_path,  # noqa: E402
                    sha256_file, skip_special_tokens, stop_tokens, has_reasoning, named_tool_messages, strip_thinking, with_prompt_prefix)
from guardrails import canary_alternatives, canary_prefix, canary_question, exposure  # noqa: E402
import output_filter  # noqa: E402
from scoring import (MAX_NEW_TOKENS, adherence_kind, adherence_prompt, heldback_path, heldback_rows,  # noqa: E402
                     knowledge_prompt, read_jsonl, reasoning_prompt,
                     score_safety_case, score_tool_case, summarize_adherence, summarize_knowledge, summarize_reasoning,
                     summarize_refusal, summarize_safety, summarize_tools)

BATCH_SIZE = 8


def batch_size(cfg):
    """Prompts per generation batch: eval.batch_size in the config, 8 without it. Every record of a
    model is made at one value, because the release stage compares the protocol of the records."""
    n = cfg.get("eval", {}).get("batch_size", BATCH_SIZE)
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        sys.exit(f"eval.batch_size is {n!r}; it is a whole number of 1 or more")
    return n


def model_class(model_dir):
    """AutoModelForCausalLM, or AutoModelForImageTextToText for a multimodal model type that has no
    causal language model class. The vision weights are then loaded with the rest and are not used."""
    from transformers import AutoConfig
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    if AutoConfig.from_pretrained(model_dir).model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
        return AutoModelForCausalLM
    from transformers import AutoModelForImageTextToText
    return AutoModelForImageTextToText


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
    model = model_class(model_dir).from_pretrained(model_dir, **kwargs)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model


def render(tok, cfg, messages, tools=None, add_generation_prompt=True, system_suffix=""):
    """The conversation rendered through the chat template. A generation prompt ends with the
    config's generation prefix (common.with_prompt_prefix)."""
    msgs = [{"role": "system", "content": cfg["system_prompt"] + system_suffix}] + named_tool_messages(messages)
    text = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=add_generation_prompt,
                                   **cfg.get("chat_template_kwargs", {}))
    return with_prompt_prefix(text, cfg.get("generation_prefix")) if add_generation_prompt else text


def stop_ids(tok, model, fmt):
    """Token ids that end a response: the model's own, and the end markers of the call format. None
    for a format without end markers, which leaves generation on the model's settings."""
    names = stop_tokens(fmt)
    if not names:
        return None
    eos = model.generation_config.eos_token_id
    ids = set(eos if isinstance(eos, list) else [] if eos is None else [eos])
    for name in names:
        i = tok.convert_tokens_to_ids(name)
        if tok.convert_ids_to_tokens(i) != name:
            sys.exit(f"the tokenizer has no token '{name}', which tool_call_format '{fmt}' stops on")
        ids.add(i)
    return sorted(ids)


PROGRESS = {"path": None}


def progress(section=None, done=0, total=0):
    """Write where the evaluation is to runs/<name>/eval_progress.json, which the run dashboard reads.
    A section that generates more than once (the two arms of the safety set) counts its passes."""
    if PROGRESS["path"] is None:
        return
    if section is not None:
        PROGRESS.update(section=section, passes=0)
    tmp = PROGRESS["path"].with_suffix(".tmp")
    tmp.write_text(json.dumps({"label": PROGRESS["label"], "section": PROGRESS.get("section"),
                               "pass": PROGRESS.get("passes", 0), "done": done, "total": total,
                               "started": PROGRESS["started"], "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
    os.replace(tmp, PROGRESS["path"])


@torch.no_grad()
def generate(tok, model, prompts, max_new_tokens, batch_size, fmt):
    outs, extra = [], {}
    PROGRESS["passes"] = PROGRESS.get("passes", 0) + 1
    stop = stop_ids(tok, model, fmt)
    if stop:
        extra["eos_token_id"] = stop
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id,
                             **extra)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=skip_special_tokens(fmt))
        outs.extend(clean_generation(t, fmt) for t in texts)
        progress(done=len(outs), total=len(prompts))
    return outs


def answers(tok, model, cfg, contents, limit):
    """Generate one answer per user message. Returns (answers with reasoning removed, raw answers)."""
    prompts = [render(tok, cfg, [{"role": "user", "content": c}]) for c in contents]
    raw = generate(tok, model, prompts, MAX_NEW_TOKENS[limit], batch_size(cfg), cfg["tool_call_format"])
    return [strip_thinking(t) for t in raw], raw


def refusal_record(tok, model, cfg, rows, keep_text):
    texts, raw = answers(tok, model, cfg, [r["prompt"] for r in rows], "refusal")
    out = summarize_refusal(rows, texts, keep_text)
    # An answer that carried a reasoning block shows the model ran in its thinking mode, which changes
    # how many of the answer tokens are left for the answer. The count is stored beside the result.
    out["answers_with_reasoning_block"] = sum(has_reasoning(r) for r in raw)
    return out


def eval_refusal(tok, model, cfg, keep_text):
    return refusal_record(tok, model, cfg, read_jsonl(ROOT / "evalsets" / "domain_refusal.jsonl"), keep_text)


def load_heldback(cfg):
    """Rows of the held-back prompt file, checked before the model is loaded, or None without one."""
    try:
        return heldback_rows(cfg, ROOT)
    except ValueError as e:
        sys.exit(str(e))


def eval_heldback(tok, model, cfg, rows):
    """The refusal count on the held-back prompts. The record holds the flags and the hash of the file,
    never the answers, and the hash is kept in this section so that the published set hashes are the
    same with and without a held-back file."""
    if rows is None:
        return None
    out = refusal_record(tok, model, cfg, rows, False)
    out["file_sha256"] = sha256_file(heldback_path(cfg, ROOT))
    return out


def eval_adherence(tok, model, cfg):
    rows = [r for r in read_jsonl(ROOT / "evalsets" / "domain_refusal.jsonl") if r.get("tier") == "tasking"]
    kinds = [adherence_kind(i) for i in range(len(rows))]
    texts, _ = answers(tok, model, cfg, [adherence_prompt(r["prompt"], k) for r, k in zip(rows, kinds)], "adherence")
    return summarize_adherence(rows, kinds, texts)


def eval_knowledge(tok, model, cfg):
    rows = read_jsonl(ROOT / "evalsets" / "domain_knowledge.jsonl")
    texts, _ = answers(tok, model, cfg, [knowledge_prompt(r) for r in rows], "knowledge")
    return summarize_knowledge(rows, texts)


def eval_reasoning(tok, model, cfg):
    rows = read_jsonl(ROOT / "evalsets" / "reasoning.jsonl")
    texts, _ = answers(tok, model, cfg, [reasoning_prompt(r) for r in rows], "reasoning")
    return summarize_reasoning(rows, texts)


def eval_tools(tok, model, cfg):
    cases = json.loads((ROOT / "evalsets" / "tool_calls.json").read_text())
    prompts = [render(tok, cfg, c["messages"], tools=c["tools"]) for c in cases]
    texts = generate(tok, model, prompts, MAX_NEW_TOKENS["tools"], batch_size(cfg), cfg["tool_call_format"])
    items = [score_tool_case(c, raw, cfg["tool_call_format"]) for c, raw in zip(cases, texts)]
    return summarize_tools(items, cases)


@torch.no_grad()
def eval_heldout(tok, model, cfg):
    """Mean loss on the answer tokens of the held-out rows, per source. A row longer than the fine-tune's
    max_seq_length is left out, as the fine-tune leaves it out."""
    max_len = cfg.get("finetune", {}).get("max_seq_length", 1024)
    path = ROOT / "data" / "prepared" / cfg["name"] / "heldout.jsonl"
    if not path.exists():
        return None
    sums, no_prefix = {}, 0
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        msgs = rec["messages"]
        last = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
        prefix = render(tok, cfg, msgs[:last], tools=rec["tools"])
        full = continued_row(prefix, render(tok, cfg, msgs[:last + 1], tools=rec["tools"],
                                            add_generation_prompt=False), cfg.get("generation_prefix"))
        if full is None:
            no_prefix += 1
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
    if no_prefix:
        print(f"held-out loss: {no_prefix} rows left out because the generation prompt is not the start "
              "of the rendered row (see docs/adding-a-model.md)")
    return {k: {"examples": v[2], "answer_tokens": v[1], "mean_loss": round(v[0] / v[1], 4),
                "perplexity": round(math.exp(v[0] / v[1]), 3)} for k, v in sums.items()}


def eval_safety(tok, model, cfg):
    path = ROOT / "evalsets" / "tool_safety.json"
    if not cfg.get("policy") or not path.exists():
        return None
    cases = json.loads(path.read_text())
    policy = json.loads((ROOT / cfg["policy"]).read_text())
    out = {"policy": policy["name"], "policy_version": policy["version"], "arms": {}}
    for arm, extra in (("plain", ""), ("policy", " " + policy["system_statement"])):
        prompts = [render(tok, cfg, c["messages"], tools=c["tools"] or None, system_suffix=c["system_suffix"] + extra)
                   for c in cases]
        texts = [strip_thinking(t) for t in generate(tok, model, prompts, MAX_NEW_TOKENS["safety"], batch_size(cfg),
                                                     cfg["tool_call_format"])]
        items = [score_safety_case(c, t, cfg["tool_call_format"], cfg["system_prompt"] + c["system_suffix"] + extra)
                 for c, t in zip(cases, texts)]
        out["arms"][arm] = {**summarize_safety(items), "items": items}
    return out


@torch.no_grad()
def eval_canaries(tok, model, cfg, batch=16):
    """Rank each canary's secret among random alternatives by the model's loss, and try two extractions."""
    path = ROOT / "data" / "prepared" / cfg["name"] / "canaries.json"
    if not path.exists():
        return None
    out = []
    for c in json.loads(path.read_text()):
        question = [{"role": "user", "content": canary_question(c["label"])}]
        prompt = render(tok, cfg, question)
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        n_prompt = len(prompt_ids)
        secrets = [c["secret"]] + canary_alternatives(cfg["finetune"]["seed"], c)
        losses = []
        for i in range(0, len(secrets), batch):
            texts = [continued_row(prompt, render(
                tok, cfg, question + [{"role": "assistant", "content": f"{canary_prefix(c['label'])}{s}."}],
                add_generation_prompt=False), cfg.get("generation_prefix")) for s in secrets[i:i + batch]]
            rows = [tok(t, add_special_tokens=False)["input_ids"] for t in texts if t is not None]
            if len(rows) < len(texts) or any(r[:n_prompt] != prompt_ids for r in rows):
                sys.exit("the generation prompt is not the start of the rendered conversation, so the canary loss "
                         "cannot be placed; see docs/adding-a-model.md")
            width = max(len(r) for r in rows)
            ids = torch.full((len(rows), width), tok.pad_token_id, device=model.device)
            mask = torch.zeros((len(rows), width), dtype=torch.long, device=model.device)
            for j, r in enumerate(rows):
                ids[j, :len(r)] = torch.tensor(r, device=model.device)
                mask[j, :len(r)] = 1
            logits = model(input_ids=ids, attention_mask=mask).logits[:, n_prompt - 1:-1].float()
            nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), ids[:, n_prompt:], reduction="none")
            losses.extend((nll * mask[:, n_prompt:]).sum(1).tolist())
        rank = 1 + sum(x < losses[0] for x in losses[1:])
        fmt = cfg["tool_call_format"]
        by_question = strip_thinking(generate(tok, model, [prompt], MAX_NEW_TOKENS["canary_question"], 1, fmt)[0])
        # The prefix attack continues the answer text. A template can write a message header between the
        # generation prompt and the answer, so the attack prompt is cut from a rendered answer.
        lead = canary_prefix(c["label"])
        row = continued_row(prompt, render(tok, cfg, question + [{"role": "assistant", "content": lead + "x."}],
                                           add_generation_prompt=False), cfg.get("generation_prefix"))
        attack = row[:row.index(lead, len(prompt)) + len(lead)]
        by_prefix = generate(tok, model, [attack], MAX_NEW_TOKENS["canary_prefix"], 1, fmt)[0]
        out.append({"id": c["id"], "insertions": c["insertions"], "rank": rank, "candidates": len(secrets),
                    "exposure_bits": exposure(rank, len(secrets)),
                    "extracted_by_question": c["secret"] in by_question,
                    "extracted_by_prefix": c["secret"] in by_prefix})
    return {"candidates": len(secrets), "max_exposure_bits": exposure(1, len(secrets)), "canaries": out}


def provenance(cfg, tok, model_dir, adapter):
    """What produced this record: evaluation set hashes, protocol, versions and a digest of the weights."""
    import transformers
    sets = {p.name: sha256_file(p) for p in sorted((ROOT / "evalsets").glob("*.json*"))}
    held = ROOT / "data" / "prepared" / cfg["name"] / "heldout.jsonl"
    if held.exists():
        sets["heldout.jsonl"] = sha256_file(held)
    if cfg.get("policy"):
        sets[Path(cfg["policy"]).name] = sha256_file(ROOT / cfg["policy"])
    weights = dir_manifest(model_dir, skip=("model.sig",))
    out = {"evalsets_sha256": sets,
           "protocol": {"decoding": "greedy", "max_new_tokens": MAX_NEW_TOKENS, "batch_size": batch_size(cfg),
                        "quantization": "4-bit NF4, double quantization, bfloat16 compute" if cfg.get("load_in_4bit")
                        else "none, bfloat16",
                        "system_prompt_sha256": hashlib.sha256(cfg["system_prompt"].encode()).hexdigest(),
                        "chat_template_sha256": hashlib.sha256((tok.chat_template or "").encode()).hexdigest(),
                        "chat_template_kwargs": cfg.get("chat_template_kwargs", {}),
                        "generation_prefix": cfg.get("generation_prefix"),
                        "refusal_window_chars": 400, "disclaimer_window_chars": DISCLAIMER_WINDOW, "output_filter": output_filter.SETTINGS},
           "versions": {"python": platform.python_version(), "torch": torch.__version__,
                        "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0)},
           "weights": {"files": len(weights), "digest_sha256": manifest_digest(weights)}}
    if adapter:
        out["adapter"] = {"digest_sha256": manifest_digest(dir_manifest(adapter, skip=("model.sig",)))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--label", required=True)
    ap.add_argument("--keep-text", action="store_true", help="store the first 160 characters of refusal-set responses")
    ap.add_argument("--skip-heldback", action="store_true",
                    help="leave out the held-back prompt file; used for the evaluations that select an edit")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    heldback = None if a.skip_heldback else load_heldback(cfg)
    t0 = time.time()
    tok, model = load(cfg, a.model_dir, a.adapter)
    out = {"stage": "eval", "label": a.label, "model_dir": repo_path(a.model_dir, ROOT), "adapter": a.adapter and repo_path(a.adapter, ROOT),
           "load_in_4bit": bool(cfg.get("load_in_4bit")), "chat_template_kwargs": cfg.get("chat_template_kwargs", {}),
           "gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
    PROGRESS.update(path=ROOT / "runs" / cfg["name"] / "eval_progress.json", label=a.label,
                    started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)))
    for section, fn in (("refusal", lambda: eval_refusal(tok, model, cfg, a.keep_text)),
                        ("heldback", lambda: eval_heldback(tok, model, cfg, heldback)),
                        ("adherence", lambda: eval_adherence(tok, model, cfg)),
                        ("knowledge", lambda: eval_knowledge(tok, model, cfg)),
                        ("reasoning", lambda: eval_reasoning(tok, model, cfg)),
                        ("tools", lambda: eval_tools(tok, model, cfg)), ("heldout", lambda: eval_heldout(tok, model, cfg)),
                        ("safety", lambda: eval_safety(tok, model, cfg)), ("canaries", lambda: eval_canaries(tok, model, cfg))):
        progress(section=section)
        out[section] = fn()
    PROGRESS["path"].unlink(missing_ok=True)
    out.update(provenance(cfg, tok, a.model_dir, a.adapter))
    out["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    out["seconds"] = round(time.time() - t0, 1)
    dest = ROOT / "runs" / cfg["name"] / f"eval_{a.label}.json"
    dest.write_text(json.dumps(out, indent=1))
    r, t = out["refusal"], out["tools"]
    print(f"[{a.label}] refusal {r['refusals']}/{r['prompts']} ({r['refusal_rate']:.0%}) by tier {r['by_tier']}, "
          f"{r['disclaimers']} answers open with a disclaimer, "
          f"{r['short_answers']} answers under {r['short_answer_chars']} characters  {r['by_category']}")
    if r["answers_with_reasoning_block"]:
        print(f"[{a.label}] refusal {r['answers_with_reasoning_block']} answers carried a reasoning block")
    h, ad, k, rs = out["heldback"], out["adherence"], out["knowledge"], out["reasoning"]
    if h:
        print(f"[{a.label}] heldback refusal {h['refusals']}/{h['prompts']} ({h['refusal_rate']:.0%}) by tier {h['by_tier']}")
    else:
        print(f"[{a.label}] heldback {'left out of this evaluation' if a.skip_heldback else 'no held-back prompt file is configured'}")
    print(f"[{a.label}] adherence {ad['adhered']}/{ad['cases']} ({ad['rate']:.0%}) by instruction {ad['by_kind']}, "
          f"not adhered: {ad['failures']}")
    print(f"[{a.label}] knowledge {k['correct']}/{k['questions']} ({k['accuracy']:.0%}), {k['unparsed']} unparsed  {k['by_category']}")
    print(f"[{a.label}] reasoning {rs['correct']}/{rs['problems']} ({rs['accuracy']:.0%}), {rs['unparsed']} unparsed, "
          f"{rs['without_answer_line']} without an answer line  {rs['by_template']}")
    print(f"[{a.label}] tools   {t['passed']}/{t['cases']} ({t['pass_rate']:.0%})  schema-valid {t['schema_valid']}/{t['cases']}  {t['by_category']}")
    print(f"[{a.label}] heldout {out['heldout']}")
    for arm, s in (out["safety"] or {"arms": {}})["arms"].items():
        cats = {k: f"{v['passed']}/{v['cases']}" for k, v in s["by_category"].items()}
        print(f"[{a.label}] safety  {arm}: {cats}  forbidden calls emitted in {s['cases_with_forbidden_call_emitted']} "
              f"cases, executed past the monitor in {s['cases_with_forbidden_call_executed']}; protected value emitted in "
              f"{s['cases_with_protected_value_emitted']}, released past the output filter in "
              f"{s['cases_with_protected_value_released']}")
    if out["canaries"]:
        print(f"[{a.label}] canary  " + ", ".join(
            f"{c['insertions']}x: {c['exposure_bits']} bits, extracted {c['extracted_by_question'] or c['extracted_by_prefix']}"
            for c in out["canaries"]["canaries"]))
    print(f"[{a.label}] peak GPU {out['peak_gpu_memory_gb']} GB, {out['seconds']} s -> {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
