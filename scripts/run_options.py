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

An unset or empty variable, or 0 for a number, leaves the config value in place. The stages a run
option turns off are printed on one line for run_pipeline.sh.

Usage: python -I scripts/run_options.py configs/<model>.json runs/<name>/run_config.json
"""
import copy
import json
import os
import sys
from pathlib import Path

EDIT_MODES = ("auto", "always", "never")
STAGES_AFTER_THE_GATE = ["finetune", "final", "guard", "release", "monitor"]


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
    if options:
        cfg["run_options"] = options
    return cfg, skip


def main():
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


if __name__ == "__main__":
    main()
