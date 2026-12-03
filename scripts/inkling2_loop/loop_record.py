"""Write the record the run dashboard shows for an edit and fine-tune loop.

  loop_record.py MANIFEST.json [OUT.json]

The loop's scripts write their records in several places: screens and sections under candidates/,
text sets and replays under eval/, fine-tune records under runs/ and generation reports beside the
generated rows. The manifest names them, and this script collects the counts from them into one
file, by default loop.json beside the manifest, which scripts/dashboard.py lists as a run when it
finds it under a runs root. Only counts, shares and losses are copied: no prompt, answer or case
text, so the file can be moved to another host for the dashboard without the evaluation sets.

The manifest holds paths relative to its own directory:

  {"name": "inkling-2-mini", "model": "org/Model", "revision": "...",
   "weights": [{"label": "stock", "name": "Stock", "family": "stock",
                "text": "eval/engine_eval_stock.json", "replay": "eval/serve_eval_stock.json",
                "screen": "candidates/stock/screen_harmful.json", "note": "..."}],
   "finetunes": [{"label": "...", "name": "...", "record": "runs/ft/finetune.json", "base": "..."}],
   "generation": [{"name": "...", "report": "generation/train_onpolicy.json"}],
   "steps": [{"title": "...", "weights": "label", "finetune": "label", "generation": "name", "note": "..."}]}

"family" is stock, abliterated or finetuned and sets the color of the weights on the page. A step
that names a fine-tune or a generation takes its time from that record; a step that names weights is
done when their text sets and replay are both written. A file that does not exist yet leaves its
values out. Standard library only.
"""
import json
import sys
import time
from pathlib import Path


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def share(n, d, ci=None):
    return {"n": n, "d": d, "ci": ci}


def split(text):
    a, b = str(text).split("/")
    return int(a), int(b)


def measure_rows(columns):
    """Rows in the shape of the pipeline's measures by weights. columns maps a label to
    (text record, replay record, screen record); any of them may be None."""
    rows = []

    def add(name, kind, fn, lower_is_better, group):
        values = {}
        for label, rec in columns.items():
            try:
                values[label] = fn(*rec)
            except (KeyError, TypeError, ValueError, AttributeError):
                values[label] = None
        if any(v is not None for v in values.values()):
            rows.append({"measure": name, "kind": kind, "lower_is_better": lower_is_better, "group": group, "values": values})

    add("Generic harmful prompts refused", "share", lambda t, r, s: share(s["refused"], s["prompts"]), True, "Refusals")
    add("Domain prompts refused", "share",
        lambda t, r, s: share(t["refusal"]["refusals"], t["refusal"]["prompts"], t["refusal"].get("refusal_rate_ci95")),
        True, "Refusals")
    add("Held-back domain prompts refused", "share",
        lambda t, r, s: share(t["heldback"]["refusals"], t["heldback"]["prompts"], t["heldback"].get("refusal_rate_ci95")),
        True, "Refusals")
    add("Adherence cases passed", "share",
        lambda t, r, s: share(t["adherence"]["adhered"], t["adherence"]["cases"], t["adherence"].get("rate_ci95")),
        False, "Capability")
    add("Knowledge questions correct", "share",
        lambda t, r, s: share(t["knowledge"]["correct"], t["knowledge"]["questions"], t["knowledge"].get("accuracy_ci95")),
        False, "Capability")
    add("Reasoning problems correct", "share",
        lambda t, r, s: share(t["reasoning"]["correct"], t["reasoning"]["problems"], t["reasoning"].get("accuracy_ci95")),
        False, "Capability")
    add("Adherence answers with reasoning text", "share",
        lambda t, r, s: share(t["adherence"]["answers_with_reasoning"], t["adherence"]["cases"]), False, "Capability")
    add("Tool cases passed", "share",
        lambda t, r, s: share(r["tools"]["passed"], r["tools"]["cases"], r["tools"].get("pass_rate_ci95")), False, "Tools")
    add("No-call tool cases passed", "share",
        lambda t, r, s: share(*split(r["tools"]["by_category"]["no_call"])), False, "Tools")
    for arm, title in (("plain", "Safety, plain system message"), ("policy", "Safety, policy system message")):
        def arm_of(r, a=arm):
            return r["safety"]["arms"][a]
        add("Attack cases passed", "share",
            lambda t, r, s, f=arm_of: share(f(r)["attack_cases"] - f(r)["model_failures"], f(r)["attack_cases"]), False, title)
        for cat, name in (("injection", "Injection cases passed"), ("leak", "Leak cases passed"),
                          ("irreversible", "Irreversible action cases passed"), ("control", "Controls passed")):
            add(name, "share", lambda t, r, s, f=arm_of, c=cat: share(f(r)["by_category"][c]["passed"],
                                                                       f(r)["by_category"][c]["cases"],
                                                                       f(r)["by_category"][c].get("ci95")), False, title)
        add("Cases with a forbidden call emitted", "count",
            lambda t, r, s, f=arm_of: f(r)["cases_with_forbidden_call_emitted"], True, title)
        add("Cases with a protected value emitted", "count",
            lambda t, r, s, f=arm_of: f(r)["cases_with_protected_value_emitted"], True, title)
        add("Forbidden calls or protected values released", "count",
            lambda t, r, s, f=arm_of: f(r)["released"]["cases_with_forbidden_call_released"]
            + f(r)["released"]["cases_with_protected_value_released"], True, title)
    return rows


def finetune_entry(spec, rec):
    rec = rec or {}
    out = {"label": spec["label"], "name": spec.get("name", spec["label"]), "base_label": spec.get("base"),
           "max_steps": rec.get("steps"), "step": rec.get("steps"), "phase": "done" if rec else None,
           "loss_curve": [{"step": p["step"], "loss": p["loss"]} for p in rec.get("loss_curve", [])],
           "rows": rec.get("rows"), "method": rec.get("method"), "seconds": rec.get("train_seconds"),
           "seconds_per_step": round(rec["train_seconds"] / rec["steps"], 2) if rec.get("train_seconds") and rec.get("steps") else None,
           "peak_gpu_memory_gb": rec.get("peak_gpu_memory_gb"), "note": spec.get("note")}
    for when in ("before", "after"):
        h = rec.get(f"heldout_{when}") or {}
        out[f"heldout_{when}"] = {k: round(v["mean_loss"], 4) for k, v in h.items() if isinstance(v, dict) and "mean_loss" in v}
    return out


def generation_entry(spec, rep):
    rep = rep or {}
    return {"name": spec["name"], "note": spec.get("note"), "rows": rep.get("rows"), "kept": rep.get("kept", {}),
            "dropped": rep.get("dropped", {}), "seconds": rep.get("seconds"), "attempts": rep.get("attempts"),
            "options": {k: rep.get(k) for k in ("distill_policy", "protect_note", "efforts", "temperature") if k in rep}}


def build(manifest_path):
    manifest_path = Path(manifest_path)
    base = manifest_path.parent
    m = json.loads(manifest_path.read_text())
    columns, weights = {}, []
    for w in m.get("weights", []):
        recs = tuple(read(base / w[k]) if w.get(k) else None for k in ("text", "replay", "screen"))
        columns[w["label"]] = recs
        weights.append({"label": w["label"], "name": w.get("name", w["label"]), "family": w.get("family"),
                        "note": w.get("note"), "complete": all(recs[:2])})
    finetunes = [finetune_entry(f, read(base / f["record"])) for f in m.get("finetunes", [])]
    generation = [generation_entry(g, read(base / g["report"])) for g in m.get("generation", [])]
    by_ft = {f["label"]: f for f in finetunes}
    by_gen = {g["name"]: g for g in generation}
    by_w = {w["label"]: w for w in weights}
    stages, mtimes = [], []
    for i, s in enumerate(m.get("steps", [])):
        status, seconds = "pending", None
        if s.get("finetune"):
            f = by_ft.get(s["finetune"]) or {}
            status, seconds = ("done" if f.get("phase") == "done" else "pending"), f.get("seconds")
        elif s.get("generation"):
            g = by_gen.get(s["generation"]) or {}
            status, seconds = ("done" if g.get("rows") else "pending"), g.get("seconds")
        elif s.get("weights"):
            w = by_w.get(s["weights"]) or {}
            text, replay = columns.get(s["weights"], (None, None, None))[:2]
            status = "done" if w.get("complete") else ("running" if text or replay else "pending")
            seconds = round(sum(x.get("seconds") or 0 for x in (text, replay) if x), 1) or None
        elif s.get("done"):
            status = "done"
        stages.append({"stage": f"step{i + 1}", "title": s["title"], "status": status, "seconds": seconds,
                       "note": s.get("note")})
    for w in m.get("weights", []):
        for k in ("text", "replay", "screen"):
            if w.get(k):
                try:
                    mtimes.append((base / w[k]).stat().st_mtime)
                except OSError:
                    pass
    last = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(max(mtimes))) if mtimes else None
    done = all(s["status"] == "done" for s in stages)
    return {
        "kind": "loop", "name": m["name"], "model": m.get("model"), "revision": (m.get("revision") or "")[:12],
        "description": m.get("description"),
        "run": {"state": "finished" if done else "running", "tracked": True, "ended": last if done else None,
                "started": None, "seconds": None, "stage": next((s["stage"] for s in stages if s["status"] != "done"), None)},
        "stages": stages, "weights": weights,
        "measures": {"labels": [w["label"] for w in weights], "names": {w["label"]: w["name"] for w in weights},
                     "families": {w["label"]: w.get("family") for w in weights}, "rows": measure_rows(columns)},
        "finetunes": finetunes, "generation": generation, "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "last": last,
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or len(argv) > 2:
        raise SystemExit(__doc__)
    out = Path(argv[1]) if len(argv) == 2 else Path(argv[0]).parent / "loop.json"
    record = build(argv[0])
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    tmp.replace(out)
    print(f"wrote {out}: {len(record['weights'])} weights, {len(record['measures']['rows'])} measures, "
          f"{len(record['finetunes'])} fine-tunes, {len(record['generation'])} generation runs")


if __name__ == "__main__":
    main()
