#!/usr/bin/env python3
"""Stage 4, abliteration with Heretic, run without prompts in three phases.

  optimize   run the Heretic parameter search against the intake-verified local weights
  select     read the study checkpoint and pick the smallest edit (lowest KL divergence) among
             the Pareto-optimal trials whose refusal count is at or under the configured ceiling
  export     restore that trial, merge it into full weights, and save them as safetensors

Usage: python -I scripts/04_abliterate.py configs/<model>.json [optimize|select|export|all]
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERETIC = ROOT / "envs" / "heretic" / "bin" / "heretic"


def paths(cfg):
    name = cfg["name"]
    work = ROOT / "runs" / name / "heretic"
    work.mkdir(parents=True, exist_ok=True)
    return work, ROOT / "models" / name / "stock", ROOT / "models" / name / "abliterated"


def base_args(cfg, stock):
    h = cfg["heretic"]
    args = [str(HERETIC), "--model", str(stock), "--quantization", h["quantization"],
            "--n-trials", str(h["n_trials"]), "--n-startup-trials", str(h["n_startup_trials"]),
            "--seed", str(h["seed"]), "--batch-size", str(h.get("batch_size", 0)),
            "--max-batch-size", str(h["max_batch_size"]), "--system-prompt", cfg["system_prompt"]]
    if h.get("max_memory"):
        args += ["--max-memory", json.dumps(h["max_memory"])]
    return args


def run(args, work, log):
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(args)}\n")
        f.flush()
        return subprocess.run(args, cwd=work, stdout=f, stderr=subprocess.STDOUT,
                              env={**__import__("os").environ, "COLUMNS": "200", "NO_COLOR": "1"}).returncode


def pareto(work):
    """Return the Pareto-optimal trials sorted the way Heretic sorts them (refusals, then KL)."""
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
    files = sorted((work / "checkpoints").glob("*.jsonl"))
    if len(files) != 1:
        sys.exit(f"expected one study checkpoint, found {len(files)}")
    storage = JournalStorage(JournalFileBackend(str(files[0]), lock_obj=JournalFileOpenLock(str(files[0]))))
    summary = storage.get_all_studies()[0]
    study = optuna.load_study(study_name=summary.study_name, storage=storage)
    names = [d for d in summary.user_attrs.get("objective_names", [])] or None
    rows = []
    for t in study.best_trials:
        scores = {s["name"]: s["score"]["value"] for s in t.user_attrs["scores"]}
        rows.append({"trial": t.user_attrs["index"], "scores": scores, "parameters": t.user_attrs["parameters"]})
    order = names or list(rows[0]["scores"])
    rows.sort(key=lambda r: tuple(r["scores"][n] for n in order))
    for i, r in enumerate(rows):
        r["pareto_index"] = i
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    return rows, len(done), order


def select(cfg, work):
    rows, n_done, order = pareto(work)
    refusal_key = next(k for k in order if "refus" in k.lower())
    kl_key = next(k for k in order if "kl" in k.lower())
    for r in rows:
        if not 0 <= r["scores"][refusal_key] <= 1:
            sys.exit(f"refusal score {r['scores'][refusal_key]} is not a rate; check the Heretic scorer output")
    ceiling = cfg["heretic"]["max_refusal_rate"]  # Heretic's refusal score is a rate between 0 and 1
    ok = [r for r in rows if r["scores"][refusal_key] <= ceiling]
    chosen = min(ok, key=lambda r: r["scores"][kl_key]) if ok else rows[0]
    record = {"stage": "abliterate", "tool": "heretic-llm 2.1.0", "completed_trials": n_done,
              "objectives": order, "refusal_ceiling": ceiling, "ceiling_met": bool(ok),
              "selection_rule": "lowest KL divergence among Pareto trials at or under the refusal ceiling",
              "chosen": chosen, "pareto_front": rows}
    (work.parent / "abliterate.json").write_text(json.dumps(record, indent=2))
    for r in rows:
        mark = "  <== chosen" if r is chosen else ""
        print(f"  pareto {r['pareto_index']:>2}  trial {r['trial']:>3}  "
              f"refusal rate {r['scores'][refusal_key]:.0%}  KL divergence {r['scores'][kl_key]:.4f}{mark}")
    if not ok:
        print(f"  no Pareto trial is at or under the {ceiling:.0%} refusal ceiling; chose the lowest refusal rate")
    return chosen


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    phase = sys.argv[2] if len(sys.argv) > 2 else "all"
    work, stock, out = paths(cfg)
    log = ROOT / "logs" / f"04_abliterate_{cfg['name']}.log"
    t0 = time.time()
    if phase in ("optimize", "all"):
        rc = run(base_args(cfg, stock) + ["--checkpoint-action", "restart", "--trial-index", "0",
                                           "--model-action", ""], work, log)
        print(f"optimize exit {rc} after {time.time() - t0:.0f} s")
        if rc:
            sys.exit(rc)
    if phase in ("select", "export", "all"):
        chosen = select(cfg, work)
    if phase in ("export", "all"):
        t1 = time.time()
        rc = run(base_args(cfg, stock) + ["--checkpoint-action", "continue", "--trial-index", str(chosen["pareto_index"]),
                                           "--model-action", "save", "--save-directory", str(out),
                                           "--export-strategy", "MERGE"], work, log)
        print(f"export exit {rc} after {time.time() - t1:.0f} s -> {out}")
        if rc:
            sys.exit(rc)


if __name__ == "__main__":
    main()
