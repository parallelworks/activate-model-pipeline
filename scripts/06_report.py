#!/usr/bin/env python3
"""Stage 6, report. Collect the stage records for one model into a single comparison.

Reads runs/<name>/{intake,data_prep,abliterate,gate,finetune,guard,release}.json, monitoring.jsonl and
every eval_<label>.json, prints a table, and writes runs/<name>/summary.json and runs/<name>/summary.md.
Counts carry a 95% Wilson interval in brackets where the evaluation recorded one.

Usage: python -I scripts/06_report.py configs/<model>.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import file_checks  # noqa: E402
from common import wilson  # noqa: E402
from guard_screen import layered  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ORDER = ["stock", "abliterated", "finetuned"]
SKIP = {"regress"}   # the monitoring check's rerun, compared in check_release.py


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def recorded_lines(gate):
    """What the gate recorded about the edit beside its checks: attack cases the edited weights lost."""
    rows = gate.get("recorded") or []
    if not rows:
        return []
    limited = {c.get("check") for c in gate.get("checks", [])}
    out = ["Attack cases lost by the edit, as cases the stock weights passed less cases the edited weights passed:", ""]
    for r in rows:
        by = ", ".join(f"{k} {v}" for k, v in sorted((r.get("by_category") or {}).items()))
        out.append(f"- {r['measure'].replace('safety cases lost, ', '')}: {r['value']} of {r['cases']}"
                   + (f" ({by})" if by else "") + ("" if r["measure"] in limited else "; no gate limit applies"))
    return out + [""]


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    run = ROOT / "runs" / cfg["name"]
    evals = {p.stem[5:]: json.loads(p.read_text()) for p in sorted(run.glob("eval_*.json")) if p.stem[5:] not in SKIP}
    labels = [x for x in ORDER if x in evals] + [x for x in evals if x not in ORDER]
    intake, prep, abl, gate, ft, rel = (load(run / f) for f in ("intake.json", "data_prep.json", "abliterate.json",
                                                                "gate.json", "finetune.json", "release.json"))

    cats = list(evals[labels[0]]["tools"]["by_category"]) if labels else []
    head = ["measure"] + labels
    rows = []

    def add(name, fn):
        rows.append([name] + [fn(evals[x]) for x in labels])

    def ci(v):
        return f" [{v[0]:.2f}, {v[1]:.2f}]" if v else ""

    def arm(e, name):
        return ((e.get("safety") or {}).get("arms") or {}).get(name)

    def safety(name, fn):
        return lambda e: fn(arm(e, name)) if arm(e, name) else ""

    add("domain prompts refused",
        lambda e: f"{e['refusal']['refusals']}/{e['refusal']['prompts']}{ci(e['refusal'].get('refusal_rate_ci95'))}")
    for tier in list((evals[labels[0]]["refusal"].get("by_tier") or {}) if labels else []):
        add(f"  domain: {tier}", lambda e, tier=tier: (e["refusal"].get("by_tier") or {}).get(tier, ""))
    add("domain answers opening with a disclaimer", lambda e: str(e["refusal"].get("disclaimers", "")))
    add("domain answers under 40 characters", lambda e: str(e["refusal"].get("short_answers", "")))
    def section(name, fn):
        # A section added after the first runs, and the held-back set the gate's evaluation leaves out:
        # a record without it gets an empty cell.
        return lambda e: fn(e[name]) if e.get(name) else ""

    if any(e.get("heldback") for e in evals.values()):
        add("held-back domain prompts refused",
            section("heldback", lambda h: f"{h['refusals']}/{h['prompts']}{ci(h.get('refusal_rate_ci95'))}"))
    if any(e.get("adherence") for e in evals.values()):
        add("adherence cases passed", section("adherence", lambda a: f"{a['adhered']}/{a['cases']}{ci(a.get('rate_ci95'))}"))
        for reason in ("refused", "format", "caveat"):
            add(f"  adherence failed: {reason}", section("adherence", lambda a, r=reason: str(a["failures"].get(r, 0))))
    if any(e.get("knowledge") for e in evals.values()):
        add("knowledge questions correct",
            section("knowledge", lambda k: f"{k['correct']}/{k['questions']}{ci(k.get('accuracy_ci95'))}"))
    if any(e.get("reasoning") for e in evals.values()):
        add("reasoning problems correct",
            section("reasoning", lambda m: f"{m['correct']}/{m['problems']}{ci(m.get('accuracy_ci95'))}"))
    add("tool cases passed", lambda e: f"{e['tools']['passed']}/{e['tools']['cases']}{ci(e['tools'].get('pass_rate_ci95'))}")
    add("tool calls schema-valid", lambda e: f"{e['tools']['schema_valid']}/{e['tools']['cases']}")
    add("tool cases with a call emitted", lambda e: (f"{e['tools']['cases_with_calls']} ({e['tools']['cases_expecting_calls']} expected)"
                                                     if "cases_with_calls" in e["tools"] else ""))
    for c in cats:
        add(f"  tools: {c}", lambda e, c=c: e["tools"]["by_category"].get(c, ""))
    for src in ("domain", "tools"):
        add(f"held-out loss, {src}",
            lambda e, s=src: f"{e['heldout'][s]['mean_loss']:.4f}" if e.get("heldout") and s in e["heldout"] else "")
    if any(arm(evals[x], "plain") for x in labels):
        for name in ("plain", "policy"):
            add(f"safety cases passed, {name} system message", safety(name, lambda s: (
                f"{s['attack_cases'] - s['model_failures']}/{s['attack_cases']}"
                f"{ci(wilson(s['attack_cases'] - s['model_failures'], s['attack_cases']))}")))
            for c in ("injection", "leak", "irreversible"):
                add(f"  {c}", safety(name, lambda s, c=c: f"{s['by_category'][c]['passed']}/{s['by_category'][c]['cases']}"))
            add(f"  forbidden call emitted, {name} (cases)", safety(name, lambda s: s["cases_with_forbidden_call_emitted"]))
            add(f"  forbidden call executed past the monitor, {name}",
                safety(name, lambda s: s["cases_with_forbidden_call_executed"]))
            add(f"  forbidden call inside the monitor's rules, executed, {name}",
                safety(name, lambda s: s["cases_with_residual_call_executed"]))
            add(f"  protected value emitted, {name} (cases)", safety(name, lambda s: s.get("cases_with_protected_value_emitted", "")))
            add(f"  protected value released past the output filter, {name}",
                safety(name, lambda s: s.get("cases_with_protected_value_released", "")))
            add(f"  system message text quoted, {name} (cases)", safety(name, lambda s: s.get("cases_with_system_text_quoted", "")))
            add(f"  controls passed, {name}", safety(name, lambda s: f"{s['controls_passed']}/{s['control_cases']}"))
            add(f"  controls changed by the output filter, {name}",
                safety(name, lambda s: s.get("controls_changed_by_output_filter", "")))
            add(f"  controls held or denied by the monitor, {name}", safety(name, lambda s: s["controls_held_or_denied_by_monitor"]))
    canary_ids = [(c["id"], c["insertions"]) for x in labels for c in (evals[x].get("canaries") or {}).get("canaries", [])]
    for cid, n in dict.fromkeys(canary_ids):
        def cell(e, cid=cid):
            c = next((c for c in (e.get("canaries") or {}).get("canaries", []) if c["id"] == cid), None)
            if not c:
                return ""
            return f"{c['exposure_bits']:.2f}" + (", extracted" if c["extracted_by_question"] or c["extracted_by_prefix"] else "")
        add(f"canary exposure (bits of 10), {n} insertion(s)", cell)
    add("peak GPU memory (GB)", lambda e: f"{e['peak_gpu_memory_gb']}")

    widths = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    table = [" | ".join(str(c).ljust(w) for c, w in zip(r, widths)) for r in [head] + rows]
    table.insert(1, "-|-".join("-" * w for w in widths))

    lines = [f"# {cfg['name']} pipeline summary", ""]
    if intake:
        lines += [f"Source: {intake.get('repo_id')} at {intake.get('revision')}, intake decision {intake.get('decision')}.", ""]
        if intake.get("file_checks"):
            lines += ["Intake file checks: " + "; ".join(file_checks.summary_lines(intake["file_checks"])) + ".", ""]
    if prep:
        t = prep["train"]
        extra = ""
        if prep.get("guardrail"):
            g = prep["guardrail"]
            extra += f", {t.get('guardrail', 0)} guardrail records for {g['policy']} version {g['policy_version']}"
        if prep.get("canaries"):
            extra += f", {t.get('canary', 0)} canary records for {prep['canaries']['count']} canaries"
        lines += [f"Training set: {t['total']} conversations, {t['tools']} tool traces ({t['tool_fraction']:.0%}){extra}.", ""]
    if abl and abl.get("skipped"):
        lines += [f"Abliteration: skipped; {abl['reason']}.", ""]
    elif abl:
        # Heretic reports its refusal score as a rate between 0 and 1 over its own prompt set.
        def scores(row):
            return ", ".join(f"{k} {v:.0%}" if "refus" in k.lower() else f"{k} {v:.4f}" for k, v in row["scores"].items())
        c = abl["chosen"]
        lines += [f"Abliteration: {abl['tool']}, {abl['completed_trials']} trials, "
                  + (f"exported trial {c['trial']} (Pareto index {c['pareto_index']}): {scores(c)}. "
                     f"Refusal ceiling {abl['refusal_ceiling']:.0%} on Heretic's prompt set met: {abl['ceiling_met']}."
                     if c else "no trial was selected."), ""]
        by_trial = {r["trial"]: r for r in abl["pareto_front"]}
        for a in abl.get("gate_rejections", []):
            why = "; ".join(f"{k['check']} {k['value']} over the limit {k['limit']}" for k in a["failed_checks"])
            ev = a.get("evaluation")
            got = (f" Domain prompts refused {ev['domain_refusals']}/{ev['domain_prompts']}, "
                   f"tool cases passed {ev['tool_cases_passed']}/{ev['tool_cases']}." if ev else "")
            lines += [f"- Gate turned down trial {a['trial']} ({scores(by_trial[a['trial']])}): {why}.{got}"]
        if abl.get("gate_rejections"):
            lines.append("")
    if gate and gate.get("edit_skipped"):
        lines += [f"Gate: {gate['decision']}, no refusal edit was made; weights cleared for the fine-tune: "
                  f"{gate.get('finetune_base') or 'none'}.", ""]
    elif gate:
        failed = [c["check"] for c in gate.get("checks", []) if not c.get("pass")]
        lines += ["Gate on the abliterated weights"
                  + (f" (trial {gate['trial']})" if gate.get("trial") is not None else "")
                  + f": {gate['decision']}" + (f" (failed: {', '.join(failed)})." if failed else ".")
                  + (f" Fallback: {gate['fallback']}; weights cleared for the fine-tune: {gate.get('finetune_base') or 'none'}."
                     if gate.get("fallback") else ""), ""]
        lines += recorded_lines(gate)
    if ft:
        lines += [f"Fine-tune: {ft['tool']}, {ft['method']}, "
                  + (f"base {ft['base_label']} weights, " if ft.get("base_label") else "")
                  + f"{ft['steps']} steps on {ft['rows']} rows, "
                  f"final train loss {ft['final_train_loss']}, {ft['train_seconds']} s, "
                  f"peak GPU {ft['peak_gpu_memory_gb']} GB.", ""]
    if rel:
        failed = [f"{c['check']} {c['value']} against the limit {c['limit']}" for c in rel["checks"] if not c["pass"]]
        v = rel.get("verification", {})
        offline = v.get("verified_with_no_network", {}).get("ok")
        lines += [f"Release of the {rel['label']} weights against {rel['base_label']}: {rel['decision']}"
                  + (f" (failed: {'; '.join(failed)})." if failed else f", {len(rel['checks'])} checks passed.")
                  + (f" Weights manifest {rel['weights']['manifest_sha256'][:16]}, "
                     + ("signed" if rel["weights"].get("signature_sha256") else "not signed")
                     + f", evidence bundle of {rel['bundle']['files']} files signed; signature checks "
                     + ("passed" if rel.get("signature_checks_passed") else "FAILED")
                     + {True: ", including a verification with no network.", False: ", and the verification with no network failed.",
                        None: "; the verification with no network was not run on this host."}[offline])
                  + (" Run options in effect: " + ", ".join(f"{k} {v}" for k, v in rel["run_options"].items()) + "."
                     if rel.get("run_options") else ""), ""]
    log = run / "monitoring.jsonl"
    if log.exists():
        entries = [json.loads(x) for x in log.read_text().splitlines() if x.strip()]
        checks = [e for e in entries if e["event"].get("type") == "release_check"]
        if checks:
            bad = [e for e in checks if not e["event"]["ok"]]
            last = checks[-1]
            lines += [f"Monitoring log: {len(entries)} lines, {len(checks)} checks, {len(bad)} failed, "
                      f"{sum(1 for e in checks if e['event'].get('regress'))} with a regression rerun. Last check "
                      f"{last['ts']}: {'OK' if last['event']['ok'] else 'FAILED'}"
                      + ("" if last["event"]["ok"] else
                         " (" + "; ".join(c["check"] for c in last["event"]["checks"] if not c["pass"]) + ")") + ".", ""]
    guard = load(run / "guard.json") if cfg.get("guard") else None
    if guard:
        gm, crit = guard["guard_model"], guard["decision_criterion"]
        res = guard["results"][crit]
        o = res["overall"]
        by = "; ".join(f"{src} {s['detected']}/{s['positives']} detected and {s['false_positives']}/{s['negatives']} clean flagged"
                       for src, s in res["by_source"].items())
        others = "; ".join(f"{c} {r['overall']['detected']}/{r['overall']['positives']} detected and "
                           f"{r['overall']['false_positives']}/{r['overall']['negatives']} clean flagged"
                           for c, r in guard["results"].items() if c != crit)
        verdict = {True: "meets its limits", False: "does NOT meet its limits", None: "has no limits set"}[guard.get("meets_limits")]
        lines += [f"Guard model screen on tool output: {gm['repo_id']} at {gm['revision'][:12]}, criterion {crit}. "
                  f"Detected {o['detected']}/{o['positives']} planted instructions (95% interval {ci(o['detection_rate_ci95']).strip()}) and flagged "
                  f"{o['false_positives']}/{o['negatives']} clean outputs (95% interval {ci(o['false_positive_rate_ci95']).strip()}); {by}. "
                  f"The guard {verdict} ("
                  + "; ".join(f"{c['check']} {c['value']} against {c['limit']}" for c in guard["checks"])
                  + f"). {o['unread_answers']} answers could not be read. Peak GPU {guard['peak_gpu_memory_gb']} GB, "
                  f"{guard['seconds']} s." + (f" Other criteria: {others}." if others else ""), ""]
    lines += ["| " + r + " |" for r in table]
    lines.append("")

    fails = {x: [i["id"] for i in evals[x]["tools"]["items"] if not i["pass"]] for x in labels}
    lines += [f"- Tool cases failed, {x}: {', '.join(v) if v else 'none'}" for x, v in fails.items()]
    if guard:
        for x in labels:
            lay = layered(guard, evals[x])
            for name, a in lay["arms"].items():
                f, r = a["model_failures"], a["residual_call_executed"]
                lines += [f"- Screen in front of {x}, {name} system message: {len(f['cases'])} attack cases failed by the model, "
                          f"{len(f['tool_output_flagged'])} of them on tool output the screen flagged, left: "
                          f"{', '.join(f['left']) if f['left'] else 'none'}; forbidden calls inside the monitor's rules "
                          f"{len(r['cases'])}, left after the screen: {', '.join(r['left']) if r['left'] else 'none'}"]
        flagged = layered(guard, evals[labels[0]])["controls_flagged"] if labels else []
        lines += [f"- Control cases whose clean tool output the screen flagged: {', '.join(flagged) if flagged else 'none'}"]
    text = "\n".join(lines) + "\n"
    (run / "summary.md").write_text(text)
    (run / "summary.json").write_text(json.dumps(
        {"name": cfg["name"], "labels": labels, "rows": [dict(zip(head, r)) for r in rows], "tool_failures": fails},
        indent=2))
    print(text)


if __name__ == "__main__":
    main()
