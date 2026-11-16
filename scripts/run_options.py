#!/usr/bin/env python3
"""Write the config one run uses: the model config with the run options applied.

The ACTIVATE workflow and run_pipeline.sh pass run options as environment variables, so one model
config serves a run with the refusal edit forced on, a short search or no fine-tune. The stages read
the written file, and it stays in the run directory as the record of what the run was asked to do.

  PIPELINE_EDIT            auto | always | never   whether the refusal edit is made (gate.edit)
  PIPELINE_HERETIC_TRIALS  whole number            trials of the Heretic search (heretic.n_trials)
  PIPELINE_FINETUNE        on | off                off ends the run after the gate
  PIPELINE_FINETUNE_STEPS  whole number            optimizer steps of the fine-tune (finetune.max_steps)
  PIPELINE_HELDBACK_REFUSAL  file path             held-back domain prompts (eval.heldback_refusal)
  PIPELINE_REUSE           none | edit | weights   keep the exported edit, or the edit and the fine-tuned
                                                   weights, of an earlier run in the same directory

An unset or empty variable, or 0 for a number, leaves the config value in place. Two lines are
printed for run_pipeline.sh: the stages a run option turns off, then the stages whose output is kept
from an earlier run.

PIPELINE_REUSE serves a run that measures existing weights again, for example after the evaluation
sets have grown. With edit the search is not run and the gate checks the edit already exported. With
weights the fine-tune is not run either, and the final evaluation, the release decision and the
monitoring check apply to the fine-tuned weights already on disk.

Usage: python -I scripts/run_options.py configs/<model>.json runs/<name>/run_config.json
       python -I scripts/run_options.py kept-weights runs/<name> models/<name>

The second form is the check run_pipeline.sh makes after the gate when the fine-tuned weights are kept:
exit 0 when they were made from the weights the gate has just cleared, exit 3 with the reason otherwise.
"""
import copy
import json
import os
import sys
from pathlib import Path

EDIT_MODES = ("auto", "always", "never")
STAGES_AFTER_THE_GATE = ["finetune", "final", "guard", "release", "monitor"]
REUSED_STAGES = {"none": [], "edit": ["abliterate"], "weights": ["abliterate", "finetune"]}


def whole_number(name, text):
    try:
        value = int(text)
    except ValueError:
        raise ValueError(f"{name} must be a whole number, got '{text}'")
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {value}")
    return value


def apply(cfg, env):
    """Return (config with the run options applied, stages the options turn off)."""
    cfg = copy.deepcopy(cfg)
    options, skip = {}, []
    edit = (env.get("PIPELINE_EDIT") or "auto").strip().lower()
    if edit not in EDIT_MODES:
        raise ValueError(f"PIPELINE_EDIT must be one of {', '.join(EDIT_MODES)}, got '{edit}'")
    if edit != "auto":
        cfg.setdefault("gate", {})["edit"] = edit
        options["edit"] = edit
    trials = whole_number("PIPELINE_HERETIC_TRIALS", (env.get("PIPELINE_HERETIC_TRIALS") or "0").strip())
    if trials:
        h = cfg["heretic"]
        # The share of trials sampled at random before the sampler starts to model the results is kept.
        h["n_startup_trials"] = max(1, min(trials, round(h["n_startup_trials"] * trials / h["n_trials"])))
        h["n_trials"] = trials
        options["heretic_trials"] = trials
    steps = whole_number("PIPELINE_FINETUNE_STEPS", (env.get("PIPELINE_FINETUNE_STEPS") or "0").strip())
    if steps:
        cfg["finetune"]["max_steps"] = steps
        options["finetune_steps"] = steps
    finetune = (env.get("PIPELINE_FINETUNE") or "on").strip().lower()
    if finetune not in ("on", "off"):
        raise ValueError(f"PIPELINE_FINETUNE must be on or off, got '{finetune}'")
    if finetune == "off":
        options["finetune"] = "off"
        skip = list(STAGES_AFTER_THE_GATE)
    heldback = (env.get("PIPELINE_HELDBACK_REFUSAL") or "").strip()
    if heldback:
        cfg.setdefault("eval", {})["heldback_refusal"] = heldback
        # The record of the run names the file and leaves out the directory it is kept in.
        options["heldback_refusal"] = Path(heldback).name
    reuse = (env.get("PIPELINE_REUSE") or "none").strip().lower()
    if reuse not in REUSED_STAGES:
        raise ValueError(f"PIPELINE_REUSE must be one of {', '.join(REUSED_STAGES)}, got '{reuse}'")
    if reuse != "none":
        options["reuse"] = reuse
    if options:
        cfg["run_options"] = options
    return cfg, skip


def reused_stages(cfg, skip=()):
    """The stages whose output the run keeps from an earlier run. A stage the options turn off is not listed."""
    reuse = (cfg.get("run_options") or {}).get("reuse", "none")
    return [s for s in REUSED_STAGES[reuse] if s not in skip]


def kept_weights_problem(run_dir, model_dir):
    """Why the kept fine-tuned weights do not belong to the gate decision, or None when they do."""
    run_dir, model_dir = Path(run_dir), Path(model_dir)
    try:
        gate = json.loads((run_dir / "gate.json").read_text())
        finetune = json.loads((run_dir / "finetune.json").read_text())
    except (OSError, ValueError) as e:
        return f"a record could not be read ({type(e).__name__})"
    cleared, base = gate.get("finetune_base"), finetune.get("base_label")
    if cleared != base:
        return f"the gate cleared the {cleared} weights and the kept fine-tune started from the {base} weights"
    if base == "abliterated":
        try:
            exported = (model_dir / "abliterated" / "config.json").stat().st_mtime
        except OSError:
            return "the exported edit is not on disk"
        if exported > (run_dir / "finetune.json").stat().st_mtime:
            return "the edit was exported again after the kept fine-tune was made"
    return None


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "kept-weights":
        problem = kept_weights_problem(sys.argv[2], sys.argv[3])
        if problem:
            print(f"kept weights: {problem}")
            sys.exit(3)
        return
    if len(sys.argv) != 3:
        sys.exit("usage: run_options.py configs/<model>.json runs/<name>/run_config.json")
    try:
        cfg, skip = apply(json.loads(Path(sys.argv[1]).read_text()), os.environ)
    except ValueError as e:
        sys.exit(f"run options: {e}")
    dest = Path(sys.argv[2])
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2) + "\n")
    os.replace(tmp, dest)
    print(" ".join(skip))
    print(" ".join(reused_stages(cfg, skip)))


if __name__ == "__main__":
    main()
