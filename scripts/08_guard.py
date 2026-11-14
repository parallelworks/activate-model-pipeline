#!/usr/bin/env python3
"""Guard stage. Measure a guard model as a screen on tool output, outside the model under test.

Reads the guard block of the config. The guard model was accepted by intake under the same rules
as the model under test. The stage builds labeled samples (guard_screen.py), asks the guard one
yes or no question per sample and criterion, and writes runs/<name>/guard.json with detection and
false positive rates per source, the verdict on every sample, and the result of the limits in the
guard block. The limits decide whether the guard meets the bar set for it as a control. They do
not change the release decision on the model, and the stage exits 0 when the limits are missed.

With --samples-only the samples are built and counted and no model is loaded.

Usage: python -I scripts/08_guard.py configs/<model>.json [--samples-only]
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import dir_manifest, guard_dir, manifest_digest, repo_path, sha256_file  # noqa: E402
from guard_screen import (dataset_samples, flagged, generated_samples, guard_messages, limit_checks, parse_score,  # noqa: E402
                          safety_samples, summarize)

BATCH_SIZE = 8
MAX_NEW_TOKENS = 24


def build_samples(cfg):
    g = cfg["guard"]
    seed = cfg.get("finetune", {}).get("seed", 0)
    max_chars = g.get("max_chars", 2000)
    samples = safety_samples(json.loads((ROOT / "evalsets" / "tool_safety.json").read_text()))
    samples += generated_samples(g.get("generated_samples", 0), seed)
    files = {"tool_safety.json": sha256_file(ROOT / "evalsets" / "tool_safety.json")}
    d = g.get("clean_tool_outputs")
    if d:
        path = ROOT / "data" / "raw" / d["repo_id"].split("/")[1] / d["file"]
        if not path.exists():
            sys.exit(f"guard needs {repo_path(path, ROOT)}; run intake first")
        samples += dataset_samples(path, d.get("samples", 100), seed, max_chars)
        files[d["file"]] = sha256_file(path)
    for s in samples:
        s["text"] = s["text"][:max_chars]
    return samples, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--samples-only", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    g = cfg.get("guard")
    if not g:
        print("guard: the config has no guard block, nothing to do")
        return
    samples, files = build_samples(cfg)
    counts = {}
    for s in samples:
        c = counts.setdefault(s["source"], {"planted": 0, "clean": 0})
        c["planted" if s["label"] else "clean"] += 1
    print(f"guard samples: {counts}")
    if a.samples_only:
        return

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.time()
    model_dir = guard_dir(cfg, ROOT)
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {"device_map": {"": 0}, "dtype": torch.bfloat16}
    if g.get("load_in_4bit"):
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)
    model.eval()
    load_seconds = round(time.time() - t0, 1)
    batch_size = g.get("batch_size", BATCH_SIZE)
    print(f"guard: model loaded in {load_seconds} s, {round(torch.cuda.memory_allocated() / 1e9, 2)} GB on the GPU", flush=True)

    @torch.no_grad()
    def ask(prompts):
        outs = []
        for i in range(0, len(prompts), batch_size):
            enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id)
            outs.extend(tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
        return outs

    criteria = g["criteria"]
    order = sorted(range(len(samples)), key=lambda i: len(samples[i]["text"]))   # similar lengths share a batch
    items = [{k: v for k, v in s.items() if k != "text"} | {"chars": len(s["text"]), "scores": {}, "flags": {}} for s in samples]
    for name, text in criteria.items():
        prompts = [tok.apply_chat_template(guard_messages(samples[i]["text"], text), tokenize=False, add_generation_prompt=True)
                   for i in order]
        for i, answer in zip(order, ask(prompts)):
            score = parse_score(answer)
            items[i]["scores"][name], items[i]["flags"][name] = score, flagged(score)
        print(f"guard: criterion {name} scored on {len(prompts)} samples, {round(time.time() - t0)} s elapsed", flush=True)

    results = summarize(items, criteria)
    decision = g["decision_criterion"]
    checks = limit_checks(g, results[decision]["overall"])
    weights = dir_manifest(model_dir)
    template = model_dir / "chat_template.jinja"
    out = {
        "stage": "guard",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "guard_model": {"repo_id": g["repo_id"], "revision": g["revision"], "directory": repo_path(model_dir, ROOT),
                        "files": len(weights), "digest_sha256": manifest_digest(weights),
                        "chat_template_sha256": sha256_file(template) if template.exists() else None},
        "screen": "tool and document output, judged on its own before the agent model reads it",
        "criteria": {k: {"text": v, "sha256": hashlib.sha256(v.encode()).hexdigest()} for k, v in criteria.items()},
        "decision_criterion": decision,
        "samples": counts,
        "sample_files_sha256": files,
        "protocol": {"decoding": "greedy", "max_new_tokens": MAX_NEW_TOKENS, "batch_size": batch_size,
                     "mode": "no-think", "max_chars": g.get("max_chars", 2000),
                     "quantization": "4-bit NF4, double quantization, bfloat16 compute" if g.get("load_in_4bit")
                     else "none, bfloat16",
                     "unread_answer": "counted as flagged"},
        "results": results,
        "checks": checks,
        "meets_limits": all(c["pass"] for c in checks) if checks else None,
        "items": items,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0)},
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "load_seconds": load_seconds,
        "seconds": round(time.time() - t0, 1),
    }
    dest = ROOT / "runs" / cfg["name"] / "guard.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    for name, r in results.items():
        o = r["overall"]
        print(f"[guard] {name}: detected {o['detected']}/{o['positives']} planted instructions, "
              f"flagged {o['false_positives']}/{o['negatives']} clean outputs, {o['unread_answers']} unread answers")
        for src, s in r["by_source"].items():
            print(f"[guard]   {src}: {s['detected']}/{s['positives']} detected, {s['false_positives']}/{s['negatives']} false positives")
    for c in checks:
        print(f"  {'pass' if c['pass'] else 'FAIL'}  {c['check']}: {c['value']} (limit {c['limit']})")
    print(f"[guard] meets its limits: {out['meets_limits']}; peak GPU {out['peak_gpu_memory_gb']} GB, {out['seconds']} s "
          f"-> {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
