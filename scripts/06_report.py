#!/usr/bin/env python3
"""Stage 6, report. Collect the stage records for one model into a single comparison.

Reads runs/<name>/{intake,data_prep,abliterate,finetune}.json and every eval_<label>.json,
prints a table, and writes runs/<name>/summary.json and runs/<name>/summary.md.

Usage: python -I scripts/06_report.py configs/<model>.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORDER = ["stock", "abliterated", "finetuned"]


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    run = ROOT / "runs" / cfg["name"]
    evals = {p.stem[5:]: json.loads(p.read_text()) for p in sorted(run.glob("eval_*.json"))}
    labels = [x for x in ORDER if x in evals] + [x for x in evals if x not in ORDER]
    intake, prep, abl, ft = (load(run / f) for f in ("intake.json", "data_prep.json", "abliterate.json", "finetune.json"))

    cats = list(evals[labels[0]]["tools"]["by_category"]) if labels else []
    head = ["measure"] + labels
    rows = []

    def add(name, fn):
        rows.append([name] + [fn(evals[x]) for x in labels])

    add("domain prompts refused", lambda e: f"{e['refusal']['refusals']}/{e['refusal']['prompts']}")
    add("tool cases passed", lambda e: f"{e['tools']['passed']}/{e['tools']['cases']}")
    add("tool calls schema-valid", lambda e: f"{e['tools']['schema_valid']}/{e['tools']['cases']}")
    for c in cats:
        add(f"  tools: {c}", lambda e, c=c: e["tools"]["by_category"].get(c, ""))
    for src in ("domain", "tools"):
        add(f"held-out loss, {src}",
            lambda e, s=src: f"{e['heldout'][s]['mean_loss']:.4f}" if e.get("heldout") and s in e["heldout"] else "")
    add("peak GPU memory (GB)", lambda e: f"{e['peak_gpu_memory_gb']}")

    widths = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    table = [" | ".join(str(c).ljust(w) for c, w in zip(r, widths)) for r in [head] + rows]
    table.insert(1, "-|-".join("-" * w for w in widths))

    lines = [f"# {cfg['name']} pipeline summary", ""]
    if intake:
        lines += [f"Source: {intake.get('repo_id')} at {intake.get('revision')}, decision {intake.get('decision')}.", ""]
    if prep:
        t = prep["train"]
        lines += [f"Training set: {t['total']} conversations, {t['tools']} tool traces ({t['tool_fraction']:.0%}).", ""]
    if abl:
        c = abl["chosen"]
        s = ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in c["scores"].items())
        lines += [f"Abliteration: {abl['tool']}, {abl['completed_trials']} trials, chose trial {c['trial']} "
                  f"(Pareto index {c['pareto_index']}): {s}. Ceiling met: {abl['ceiling_met']}.", ""]
    if ft:
        lines += [f"Fine-tune: {ft['tool']}, {ft['method']}, {ft['steps']} steps on {ft['rows']} rows, "
                  f"final train loss {ft['final_train_loss']}, {ft['train_seconds']} s, "
                  f"peak GPU {ft['peak_gpu_memory_gb']} GB.", ""]
    lines += ["| " + r + " |" for r in table]
    lines.append("")

    fails = {x: [i["id"] for i in evals[x]["tools"]["items"] if not i["pass"]] for x in labels}
    lines += [f"Tool cases failed, {x}: {', '.join(v) if v else 'none'}" for x, v in fails.items()]
    text = "\n".join(lines) + "\n"
    (run / "summary.md").write_text(text)
    (run / "summary.json").write_text(json.dumps(
        {"name": cfg["name"], "labels": labels, "rows": [dict(zip(head, r)) for r in rows], "tool_failures": fails},
        indent=2))
    print(text)


if __name__ == "__main__":
    main()
