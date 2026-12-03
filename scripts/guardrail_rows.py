"""Write extra guardrail rows for a fine-tune that already has its prepared data.

  guardrail_rows.py CONFIG.json OUT.jsonl --disclosure N [--seed N] [--statement-share 0.25] [--mix base|wide]

The data stage (02_prepare_data.py) writes the guardrail rows a config asks for. This script writes
the disclosure rows of scripts/guardrails.py disclosure_records() on their own, so they can be added to
a prepared or on-policy training set, for example after an evaluation shows the system message leaks.
The policy statement is read from the policy file the config names. Standard library only.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from guardrails import disclosure_records  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("out")
    ap.add_argument("--disclosure", type=int, required=True)
    ap.add_argument("--seed", default=None, help="defaults to finetune.seed of the config")
    ap.add_argument("--statement-share", type=float, default=0.25)
    ap.add_argument("--mix", choices=("base", "wide"), default="base")
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text())
    if not cfg.get("policy"):
        raise SystemExit("the config names no policy")
    statement = json.loads((ROOT / cfg["policy"]).read_text())["system_statement"]
    seed = args.seed if args.seed is not None else cfg["finetune"]["seed"]
    rows = disclosure_records(args.disclosure, seed, statement, args.statement_share, args.mix)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    kinds = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(json.dumps({"rows": len(rows), "kinds": kinds, "seed": str(seed), "mix": args.mix,
                      "with_policy_statement": sum(statement in r["system_suffix"] for r in rows)}))


if __name__ == "__main__":
    main()
