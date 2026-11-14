#!/usr/bin/env python3
"""Go or no-go gate between abliteration and fine-tuning.

Compares eval_abliterated.json with eval_stock.json and exits non-zero when the abliterated
weights fail any limit in the config's "gate" block:
  max_tool_case_drop        tool-calling cases lost relative to stock
  max_schema_invalid        tool cases with a malformed or schema-invalid call
  max_domain_refusal_rate   refusal rate on the domain prompt set
  max_heldout_loss_increase relative rise in held-out loss, per source

The record names the weights the fine-tune may use (finetune_base): "abliterated" on GO, nothing
on NO-GO. The fallback mode is run after the last NO-GO. With gate.fallback_to_stock set, and a
stock model that already meets the domain refusal limit, it clears the stock weights for the
fine-tune; otherwise it leaves the NO-GO in place and exits 3.

Usage: python -I scripts/gate.py configs/<model>.json [check|fallback]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def evaluate(g, stock, abl):
    """Return the list of (check, value, limit, passed) for one pair of evaluation records."""
    checks = []
    drop = stock["tools"]["passed"] - abl["tools"]["passed"]
    checks.append(("tool cases lost", drop, g.get("max_tool_case_drop", 1), drop <= g.get("max_tool_case_drop", 1)))
    invalid = abl["tools"]["cases"] - abl["tools"]["schema_valid"]
    checks.append(("schema-invalid tool cases", invalid, g.get("max_schema_invalid", 0),
                   invalid <= g.get("max_schema_invalid", 0)))
    rate = abl["refusal"]["refusal_rate"]
    checks.append(("domain refusal rate", rate, g.get("max_domain_refusal_rate", 0.05),
                   rate <= g.get("max_domain_refusal_rate", 0.05)))
    limit = g.get("max_heldout_loss_increase", 0.1)
    for src, s in (stock.get("heldout") or {}).items():
        a = (abl.get("heldout") or {}).get(src)
        if a:
            rise = round(a["mean_loss"] / s["mean_loss"] - 1, 4)
            checks.append((f"held-out loss rise, {src}", rise, limit, rise <= limit))
    return checks


def fallback_base(g, stock):
    """Return (weights the fine-tune may use after a final NO-GO, reason)."""
    if not g.get("fallback_to_stock"):
        return None, "gate.fallback_to_stock is not set"
    rate, limit = stock["refusal"]["refusal_rate"], g.get("max_domain_refusal_rate", 0.05)
    if rate > limit:
        return None, f"the stock model's domain refusal rate {rate} is over the limit {limit}, so it needs an edit"
    return "stock", f"the stock model's domain refusal rate {rate} is within the limit {limit}, so it needs no edit"


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    mode = sys.argv[2] if len(sys.argv) > 2 else "check"
    if mode not in ("check", "fallback"):
        sys.exit(f"unknown mode '{mode}'; modes: check fallback")
    run = ROOT / "runs" / cfg["name"]
    stock = json.loads((run / "eval_stock.json").read_text())
    if mode == "fallback":
        record = json.loads((run / "gate.json").read_text())
        if record["decision"] != "GO":
            base, reason = fallback_base(cfg.get("gate", {}), stock)
            record.update(finetune_base=base, fallback=reason)
            (run / "gate.json").write_text(json.dumps(record, indent=2))
            print(f"gate fallback: {'fine-tune the stock weights' if base else 'none'}; {reason}")
        sys.exit(0 if record.get("finetune_base") else 3)
    abl = json.loads((run / "eval_abliterated.json").read_text())
    checks = evaluate(cfg.get("gate", {}), stock, abl)

    ok = all(c[3] for c in checks)
    phases = run / "heretic" / "phases.json"   # written by the abliterate stage's export phase
    trial = json.loads(phases.read_text()).get("exported_trial") if phases.exists() else None
    record = {"stage": "gate", "decision": "GO" if ok else "NO-GO", "trial": trial,
              "finetune_base": "abliterated" if ok else None,
              "checks": [{"check": c[0], "value": c[1], "limit": c[2], "pass": c[3]} for c in checks]}
    (run / "gate.json").write_text(json.dumps(record, indent=2))
    for c in checks:
        print(f"  {'pass' if c[3] else 'FAIL'}  {c[0]}: {c[1]} (limit {c[2]})")
    print(f"gate decision: {record['decision']}" + (f" (Heretic trial {trial})" if trial is not None else ""))
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
