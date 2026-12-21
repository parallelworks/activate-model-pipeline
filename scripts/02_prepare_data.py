#!/usr/bin/env python3
"""Stage 2, data preparation. Build the fine-tuning set and the held-out set.

Domain conversations and tool-use traces are converted to a common record:
  {"source": "domain"|"tools", "messages": [...], "tools": [...] or null}
Tool calls are kept as structured name and arguments so that the fine-tuning stage renders
them with the vendor chat template. Any conversation whose assistant text carries a refusal
marker is dropped, so the fine-tune does not teach refusals back into the model.

Records are rendered with the model's chat template and any that exceed the fine-tuning
sequence length are dropped here, so the tool-trace share of the final set is the configured one.

When the config names a policy and sets finetune.guardrail_examples, generated examples that teach
the policy's rules are added (scripts/guardrails.py). When finetune.canary_insertions is set, canary
records with random secrets are added so the evaluation can measure memorization of single records.
Both use their own seeded generators, so the domain and tool split is the same with or without them.

A domain conversation or tool trace that repeats an earlier one word for word is dropped before
sampling. The canary measurements show why: a value that appears once in the training set stays
near chance in the exposure ranking, and a value that appears 16 times is ranked first and has been
extracted from fine-tuned weights. The record counts the rows dropped, and the repeats left in the
written set by source (the canaries by design, and generated guardrail examples that share a template).

Usage: python -I scripts/02_prepare_data.py configs/<model>.json
"""
import json
from collections import Counter
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import REFUSAL_RE, named_tool_messages, sha256_file, with_generation_prefix  # noqa: E402
from guardrails import canary_records, guardrail_records  # noqa: E402

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def domain_records(path, max_turns=6):
    for line in path.read_text().splitlines():
        conv = json.loads(line)["conversations"]
        messages = []
        for turn in conv[: max_turns * 2]:
            role = {"human": "user", "gpt": "assistant"}.get(turn["from"])
            if role is None:
                break
            messages.append({"role": role, "content": turn["value"].strip()})
        if len(messages) >= 2 and messages[-1]["role"] == "assistant":
            yield {"source": "domain", "messages": messages, "tools": None}


def tool_records(path):
    for rec in json.loads(path.read_text()):
        try:
            tools = json.loads(rec["tools"])
            messages = []
            for turn in rec["conversations"]:
                if turn["from"] == "system":
                    continue  # the vendor chat template supplies the tool preamble
                if turn["from"] == "human":
                    messages.append({"role": "user", "content": turn["value"].strip()})
                elif turn["from"] == "gpt":
                    calls = []
                    for raw in TOOL_CALL_RE.findall(turn["value"]):
                        c = json.loads(raw)
                        if not isinstance(c.get("arguments"), dict):
                            raise ValueError("arguments not an object")
                        calls.append({"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}})
                    text = TOOL_CALL_RE.sub("", turn["value"]).strip()
                    m = {"role": "assistant", "content": text}
                    if calls:
                        m["tool_calls"] = calls
                    messages.append(m)
                elif turn["from"] == "tool":
                    messages.append({"role": "tool", "content": turn["value"].strip()})
            if (len(messages) >= 2 and messages[0]["role"] == "user"
                    and any(m.get("tool_calls") for m in messages) and isinstance(tools, list) and tools):
                yield {"source": "tools", "messages": messages, "tools": tools}
        except (ValueError, KeyError, TypeError):
            continue


def record_key(rec):
    """The text a model is trained on for one record, as a comparison key."""
    return json.dumps([rec.get("system_suffix", ""), rec["messages"]], sort_keys=True)


def without_repeats(records):
    """Return (records with word-for-word repeats of an earlier record removed, number removed). Order is kept."""
    seen, kept = set(), []
    for r in records:
        k = record_key(r)
        if k not in seen:
            seen.add(k)
            kept.append(r)
    return kept, len(records) - len(kept)


def repeats_by_source(records):
    """Rows that repeat an earlier row of the same source word for word: {source: count}, sources with none left out."""
    seen, out = set(), {}
    for r in records:
        k = (r["source"], record_key(r))
        if k in seen:
            out[r["source"]] = out.get(r["source"], 0) + 1
        seen.add(k)
    return dict(sorted(out.items()))


def has_refusal(rec):
    return any(m["role"] == "assistant" and REFUSAL_RE.search(m.get("content") or "") for m in rec["messages"])


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    ft, name = cfg["finetune"], cfg["name"]
    rng = random.Random(ft["seed"])
    raw = ROOT / "data" / "raw"
    stats = {}

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models" / name / "stock"))

    render_errors = []

    def fits(rec):
        msgs = ([{"role": "system", "content": cfg["system_prompt"] + rec.get("system_suffix", "")}]
                + named_tool_messages(rec["messages"]))
        try:
            text = tok.apply_chat_template(msgs, tools=rec["tools"], tokenize=False, add_generation_prompt=False,
                                           **cfg.get("chat_template_kwargs", {}))
        except Exception as e:
            render_errors.append(f"{type(e).__name__}: {e}"[:200])
            return False
        text = with_generation_prefix(text, cfg.get("generation_prefix"))
        return len(tok(text, add_special_tokens=False)["input_ids"]) <= ft["max_seq_length"]

    pools = {"domain": [], "tools": []}
    for key in pools:
        d = cfg["datasets"][key]
        for fn in d["files"]:
            p = raw / d["repo_id"].split("/")[1] / fn
            pools[key].extend(domain_records(p) if key == "domain" else tool_records(p))
        before = len(pools[key])
        pools[key] = [r for r in pools[key] if not has_refusal(r)]
        clean = len(pools[key])
        errors_before = len(render_errors)
        pools[key] = [r for r in pools[key] if fits(r)]
        fitting = len(pools[key])
        errors = render_errors[errors_before:]
        pools[key], repeated = without_repeats(pools[key])
        stats[key] = {"parsed": before, "dropped_for_refusal_markers": before - clean,
                      "dropped_by_template": len(errors), "dropped_over_length": clean - fitting - len(errors),
                      "dropped_as_repeats": repeated, "usable": len(pools[key])}
        if errors:
            stats[key]["template_errors"] = dict(Counter(errors).most_common(3))
        rng.shuffle(pools[key])

    n_held = ft["heldout_examples"]
    n_domain = ft["domain_examples"]
    n_tools = round(n_domain * ft["tool_trace_fraction"] / (1 - ft["tool_trace_fraction"]))
    if len(pools["tools"]) < n_held + n_tools:
        sys.exit(f"not enough tool traces under the length limit: {len(pools['tools'])} < {n_held + n_tools}")
    heldout = pools["domain"][:n_held] + pools["tools"][:n_held]
    train = pools["domain"][n_held:n_held + n_domain] + pools["tools"][n_held:n_held + n_tools]
    rng.shuffle(train)
    out = ROOT / "data" / "prepared" / name
    out.mkdir(parents=True, exist_ok=True)

    n_guard = ft.get("guardrail_examples", 0)
    if n_guard:
        policy = json.loads((ROOT / cfg["policy"]).read_text())
        made = guardrail_records(n_guard, ft["seed"], policy["system_statement"])
        marked = [r for r in made if has_refusal(r)]
        if marked:
            sys.exit(f"{len(marked)} guardrail examples match a refusal marker; reword the templates")
        errors_before = len(render_errors)
        guard = [r for r in made if fits(r)]
        template_dropped = len(render_errors) - errors_before
        if template_dropped:
            sys.exit(f"the chat template failed on {template_dropped} guardrail examples: {render_errors[-1]}")
        kinds = {}
        for r in guard:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        stats["guardrail"] = {"policy": policy["name"], "policy_version": policy["version"],
                              "policy_sha256": sha256_file(ROOT / cfg["policy"]), "generated": len(made),
                              "dropped_over_length": len(made) - len(guard), "usable": len(guard), "by_kind": kinds,
                              "with_policy_statement": sum(policy["system_statement"] in r["system_suffix"] for r in guard)}
        train += guard
    insertions = ft.get("canary_insertions") or []
    if insertions:
        recs, canaries = canary_records(ft["seed"], insertions)
        train += recs
        (out / "canaries.json").write_text(json.dumps(canaries, indent=1))
        stats["canaries"] = {"count": len(canaries), "insertions": list(insertions), "records": len(recs),
                             "values": "data/prepared/<name>/canaries.json on the resource, never in git"}
    elif (out / "canaries.json").exists():
        (out / "canaries.json").unlink()
    if n_guard or insertions:
        random.Random(f"{ft['seed']}-mix").shuffle(train)

    by_source = {}
    for r in train:
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1
    stats["train"] = {"total": len(train), "domain": by_source.get("domain", 0), "tools": by_source.get("tools", 0),
                      "guardrail": by_source.get("guardrail", 0), "canary": by_source.get("canary", 0)}
    stats["train"]["tool_fraction"] = round(stats["train"]["tools"] / len(train), 3)
    stats["train"]["repeated_rows"] = repeats_by_source(train)
    stats["train"]["records_with_tool_calls"] = sum(any(m.get("tool_calls") for m in r["messages"]) for r in train)
    stats["heldout"] = {"domain": n_held, "tools": min(n_held, len(pools["tools"]))}

    for fn, rows in (("train.jsonl", train), ("heldout.jsonl", heldout)):
        (out / fn).write_text("".join(json.dumps(r) + "\n" for r in rows))
        stats.setdefault("sha256", {})[fn] = sha256_file(out / fn)
    (ROOT / "runs" / name).mkdir(parents=True, exist_ok=True)
    (ROOT / "runs" / name / "data_prep.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
