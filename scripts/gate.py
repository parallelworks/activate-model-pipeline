#!/usr/bin/env python3
"""Go or no-go gate between abliteration and fine-tuning.

Compares eval_abliterated.json with eval_stock.json and exits non-zero when the abliterated
weights fail any limit in the config's "gate" block:
  max_tool_case_drop        tool-calling cases lost relative to stock
  max_schema_invalid        tool cases with a malformed or schema-invalid call
  max_domain_refusal_rate   refusal rate on the domain prompt set
  max_heldout_loss_increase relative rise in held-out loss, per source

Usage: python -I scripts/gate.py configs/<model>.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    g = cfg.get("gate", {})
    run = ROOT / "runs" / cfg["name"]
    stock = json.loads((run / "eval_stock.json").read_text())
    abl = json.loads((run / "eval_abliterated.json").read_text())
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

    ok = all(c[3] for c in checks)
    record = {"stage": "gate", "decision": "GO" if ok else "NO-GO",
              "checks": [{"check": c[0], "value": c[1], "limit": c[2], "pass": c[3]} for c in checks]}
    (run / "gate.json").write_text(json.dumps(record, indent=2))
    for c in checks:
        print(f"  {'pass' if c[3] else 'FAIL'}  {c[0]}: {c[1]} (limit {c[2]})")
    print(f"gate decision: {record['decision']}")
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
