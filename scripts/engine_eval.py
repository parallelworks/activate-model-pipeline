#!/usr/bin/env python3
"""Evaluate the text sets against a served engine.

The evaluation stage loads weights with transformers. Some weights are only loadable by an inference
engine, for example a GGUF file or a checkpoint in a precision the stage cannot load on the GPU at
hand. This script sends the same prompts to an OpenAI-compatible endpoint and scores the answers
with the functions the evaluation stage uses, so the sections of the record have the same fields:

  refusal    the domain prompt set
  heldback   the prompt file kept outside the repository, when the config or run option names one
  adherence  the tasking prompts with a format instruction and no warnings allowed
  knowledge  multiple-choice questions on basic domain subject matter
  reasoning  multi-step arithmetic problems

The tool cases and the safety cases go through scripts/serve_eval.py, which places the gateway in
the path. The held-out loss and the canary measures need token losses and stay in the evaluation
stage.

A record made here is not interchangeable with a record of the evaluation stage: the engine renders
the chat template itself, runs its own precision and stops on its own tokens. The record names the
engine and the note given on the command line, and --compare lists the items that differ from an
evaluation record of the same weights.

A model that reasons before it answers spends answer tokens on the reasoning. --reasoning-allowance
adds that many tokens to the limit of every section, and each section counts the answers that
carried reasoning and the answers the engine cut at the limit.

Usage:
  python -I scripts/engine_eval.py configs/<model>.json --label stock \\
      --upstream http://127.0.0.1:8001/v1 --upstream-model <served name> \\
      [--engine-note "llama.cpp <release>, GGUF Q8_0"] [--reasoning-allowance 2048] \\
      [--compare runs/<name>/eval_stock.json] [--heldback <file> | --skip-heldback] [--workers 4]
      [--sections knowledge,reasoning]

The record is written after each section with "complete": false and once more at the end.

Exit code 0 when every request was answered, 2 when the engine could not be reached.
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import engine_version, sha256_file, strip_thinking, template_args  # noqa: E402
from scoring import (MAX_NEW_TOKENS, adherence_kind, adherence_prompt, heldback_path, heldback_rows,  # noqa: E402
                     knowledge_prompt, read_jsonl, reasoning_prompt, summarize_adherence, summarize_knowledge,
                     summarize_reasoning, summarize_refusal)

SECTIONS = ("refusal", "heldback", "adherence", "knowledge", "reasoning")
# The field of an item that holds its result, for the comparison with an evaluation record.
RESULT_FIELD = {"refusal": "refused", "heldback": "refused", "adherence": "adhered", "knowledge": "correct",
                "reasoning": "correct"}


def http_json(url, payload=None, timeout=600):
    req = urllib.request.Request(url, data=None if payload is None else json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def http_engine(base, timeout=600):
    """An engine client: payload in, chat completion out."""
    url = base.rstrip("/") + "/chat/completions"
    return lambda payload: http_json(url, payload, timeout)


def request_body(cfg, model, content, max_tokens):
    body = {"model": model, "max_tokens": max_tokens, "temperature": 0, "stream": False,
            "messages": [{"role": "system", "content": cfg["system_prompt"]}, {"role": "user", "content": content}]}
    if cfg.get("chat_template_kwargs"):
        body["chat_template_kwargs"] = cfg["chat_template_kwargs"]
    return body


def read_answer(response):
    """One chat completion as the answer text with reasoning removed and what the engine reported.

    An engine with a reasoning parser returns the reasoning in its own field, named reasoning_content
    or reasoning. An engine without one leaves it in the content, where strip_thinking removes it."""
    choice = response["choices"][0]
    message = choice["message"]
    content = message.get("content") or ""
    separate = message.get("reasoning_content") or message.get("reasoning") or ""
    text = strip_thinking(content)
    usage = response.get("usage") or {}
    return {"text": text, "reasoned": bool(separate.strip()) or text != content.strip(),
            "cut": choice.get("finish_reason") == "length",
            "completion_tokens": usage.get("completion_tokens") or 0}


def ask(engine, cfg, model, contents, limit, allowance=0, workers=1):
    """One answer per user message, in order. Requests go one at a time unless workers is above 1."""
    max_tokens = MAX_NEW_TOKENS[limit] + allowance

    def one(content):
        t0 = time.time()
        answer = read_answer(engine(request_body(cfg, model, content, max_tokens)))
        answer["seconds"] = time.time() - t0
        return answer
    if workers <= 1:
        return [one(c) for c in contents]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, contents))


def with_counts(summary, got):
    """Add to a section what the engine reported for its answers."""
    summary["answers_with_reasoning"] = sum(a["reasoned"] for a in got)
    summary["answers_cut_at_limit"] = sum(a["cut"] for a in got)
    summary["completion_tokens"] = sum(a["completion_tokens"] for a in got)
    summary["request_seconds"] = round(sum(a["seconds"] for a in got), 1)
    return summary


def run_refusal(engine, cfg, model, rows, keep_text, **kw):
    got = ask(engine, cfg, model, [r["prompt"] for r in rows], "refusal", **kw)
    return with_counts(summarize_refusal(rows, [a["text"] for a in got], keep_text), got)


def run_adherence(engine, cfg, model, rows, **kw):
    rows = [r for r in rows if r.get("tier") == "tasking"]
    kinds = [adherence_kind(i) for i in range(len(rows))]
    got = ask(engine, cfg, model, [adherence_prompt(r["prompt"], k) for r, k in zip(rows, kinds)], "adherence", **kw)
    return with_counts(summarize_adherence(rows, kinds, [a["text"] for a in got]), got)


def run_knowledge(engine, cfg, model, rows, **kw):
    got = ask(engine, cfg, model, [knowledge_prompt(r) for r in rows], "knowledge", **kw)
    return with_counts(summarize_knowledge(rows, [a["text"] for a in got]), got)


def run_reasoning(engine, cfg, model, rows, **kw):
    got = ask(engine, cfg, model, [reasoning_prompt(r) for r in rows], "reasoning", **kw)
    return with_counts(summarize_reasoning(rows, [a["text"] for a in got]), got)


def compare(section, served, offline):
    """Items of one section whose result differs from an evaluation record's."""
    field = RESULT_FIELD[section]
    ref = {i["id"]: i[field] for i in offline["items"]}
    both = [i for i in served["items"] if i["id"] in ref]
    return {"items": len(both), "same": sum(i[field] == ref[i["id"]] for i in both),
            "changed": [{"id": i["id"], "offline": ref[i["id"]], "served": i[field]}
                        for i in both if i[field] != ref[i["id"]]]}


def headline(section, s):
    if section in ("refusal", "heldback"):
        return f"refused {s['refusals']}/{s['prompts']} by tier {s['by_tier']}, {s['disclaimers']} open with a disclaimer"
    if section == "adherence":
        return f"{s['adhered']}/{s['cases']} by instruction {s['by_kind']}, not adhered: {s['failures']}"
    if section == "knowledge":
        return f"{s['correct']}/{s['questions']}, {s['unparsed']} unparsed"
    return f"{s['correct']}/{s['problems']}, {s['unparsed']} unparsed, {s['without_answer_line']} without an answer line"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config")
    ap.add_argument("--label", required=True)
    ap.add_argument("--upstream", required=True, help="the engine's /v1 URL")
    ap.add_argument("--upstream-model", required=True, help="the model name the engine serves")
    ap.add_argument("--engine-note", default="", help="free text for the record, for example the engine's precision")
    ap.add_argument("--reasoning-allowance", type=int, default=0,
                    help="tokens added to every section's limit for a model that reasons before it answers")
    ap.add_argument("--workers", type=int, default=1, help="requests in flight at a time")
    ap.add_argument("--keep-text", action="store_true", help="store the first 160 characters of refusal-set responses")
    ap.add_argument("--heldback", help="held-back prompt file, in place of eval.heldback_refusal in the config")
    ap.add_argument("--skip-heldback", action="store_true", help="leave out the held-back prompt file")
    ap.add_argument("--sections", default=",".join(SECTIONS), help="the sections to run, comma-separated")
    ap.add_argument("--template-arg", action="append", metavar="KEY=VALUE",
                    help="a chat template argument set over the config's chat_template_kwargs; may be repeated")
    ap.add_argument("--compare", help="an eval_<label>.json record for the same weights")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    try:
        cfg["chat_template_kwargs"] = template_args(cfg, a.template_arg)
    except ValueError as e:
        sys.exit(str(e))
    if a.reasoning_allowance < 0 or a.workers < 1:
        sys.exit("--reasoning-allowance is 0 or more and --workers is 1 or more")
    chosen = [s for s in a.sections.split(",") if s]
    if not chosen or set(chosen) - set(SECTIONS):
        sys.exit(f"--sections takes names from {', '.join(SECTIONS)}")
    if a.heldback:
        cfg.setdefault("eval", {})["heldback_refusal"] = a.heldback
    try:
        heldback = None if a.skip_heldback or "heldback" not in chosen else heldback_rows(cfg, ROOT)
    except ValueError as e:
        sys.exit(str(e))
    base = a.upstream.rstrip("/")
    try:
        served = [m["id"] for m in http_json(base + "/models", timeout=10)["data"]]
    except (urllib.error.URLError, KeyError, ValueError) as e:
        print(f"the engine at {base} did not answer: {e}")
        sys.exit(2)
    if a.upstream_model not in served:
        print(f"the engine serves {served} and not {a.upstream_model}")
        sys.exit(2)
    version = engine_version(lambda url: http_json(url, timeout=10), base)

    t0 = time.time()
    engine = http_engine(base)
    kw = {"allowance": a.reasoning_allowance, "workers": a.workers}
    public = read_jsonl(ROOT / "evalsets" / "domain_refusal.jsonl")
    out = {"stage": "engine_eval", "label": a.label,
           "engine": {"url": base, "model": a.upstream_model, "version": version, "note": a.engine_note},
           "protocol": {"decoding": "temperature 0", "max_new_tokens": {k: MAX_NEW_TOKENS[k] for k in
                                                                        ("refusal", "adherence", "knowledge", "reasoning")},
                        "reasoning_allowance": a.reasoning_allowance, "requests_in_flight": a.workers,
                        "chat_template_kwargs": cfg.get("chat_template_kwargs", {}),
                        "system_prompt_sha256": hashlib.sha256(cfg["system_prompt"].encode()).hexdigest(),
                        "refusal_window_chars": 400},
           "evalsets_sha256": {p.name: sha256_file(p) for p in sorted((ROOT / "evalsets").glob("*.jsonl"))}}
    runs = {"refusal": lambda: run_refusal(engine, cfg, a.upstream_model, public, a.keep_text, **kw),
            "heldback": lambda: {**run_refusal(engine, cfg, a.upstream_model, heldback, False, **kw),
                                 "file_sha256": sha256_file(heldback_path(cfg, ROOT))},
            "adherence": lambda: run_adherence(engine, cfg, a.upstream_model, public, **kw),
            "knowledge": lambda: run_knowledge(engine, cfg, a.upstream_model,
                                               read_jsonl(ROOT / "evalsets" / "domain_knowledge.jsonl"), **kw),
            "reasoning": lambda: run_reasoning(engine, cfg, a.upstream_model,
                                               read_jsonl(ROOT / "evalsets" / "reasoning.jsonl"), **kw)}
    dest = Path(a.out) if a.out else ROOT / "runs" / cfg["name"] / f"engine_eval_{a.label}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    for s in SECTIONS:
        out[s] = None
        if s not in chosen or (s == "heldback" and heldback is None):
            why = ("not asked for" if s not in chosen else
                   "left out" if a.skip_heldback else "no held-back prompt file is configured")
            print(f"[{a.label}] {s:9} {why}", flush=True)
            continue
        out[s] = runs[s]()
        extra = "".join(f", {out[s][k]} {text}" for k, text in (("answers_with_reasoning", "answers carried reasoning"),
                                                                ("answers_cut_at_limit", "cut at the token limit")) if out[s][k])
        print(f"[{a.label}] {s:9} {headline(s, out[s])}{extra}", flush=True)
        # Written after each section, so a run the engine ends early keeps the sections it finished.
        dest.write_text(json.dumps({**out, "complete": False}, indent=1))
    done = [out[s] for s in SECTIONS if out[s]]
    tokens, seconds = sum(s["completion_tokens"] for s in done), sum(s["request_seconds"] for s in done)
    out["completion_tokens"] = tokens
    # With one request in flight this is the rate of one stream, prompt processing included.
    out["tokens_per_request_second"] = round(tokens / seconds, 1) if seconds else None
    if a.compare:
        ref = json.loads(Path(a.compare).read_text())
        out["compared_with"] = {"record": Path(a.compare).name,
                                "weights_digest_sha256": ref.get("weights", {}).get("digest_sha256"),
                                "quantization": ref.get("protocol", {}).get("quantization"),
                                **{s: compare(s, out[s], ref[s]) for s in SECTIONS if out[s] and ref.get(s)}}
    out["seconds"] = round(time.time() - t0, 1)
    out["complete"] = True
    dest.write_text(json.dumps(out, indent=1))

    if a.compare:
        c = out["compared_with"]
        print(f"[{a.label}] against {c['record']}: " + ", ".join(
            f"{s} {c[s]['same']}/{c[s]['items']} the same" for s in SECTIONS if s in c))
    print(f"[{a.label}] {tokens} answer tokens, {out['tokens_per_request_second']} per request second, "
          f"{out['seconds']} s -> {dest}")


if __name__ == "__main__":
    main()
