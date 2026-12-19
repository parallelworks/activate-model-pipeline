#!/usr/bin/env python3
"""Stage 4, abliteration with Heretic, run without prompts in three phases.

  optimize   run the Heretic parameter search against the intake-verified local weights
  select     read the study checkpoint and pick the smallest edit (lowest KL divergence) among
             the Pareto-optimal trials whose refusal rate is at or under the configured ceiling
  export     write the choice into the checkpoint's stored settings, continue the study so that
             Heretic restores that trial, merges it into full weights and saves safetensors,
             then check that the restored trial is the chosen one. With "merge_method": "stream"
             in the config Heretic saves the adapter only and merge_adapter.py merges it into the
             stock weights one tensor at a time, for models whose full weights exceed system memory
  next       after a gate NO-GO: record the rejection, select the next smaller edit and export
             it; exits 3 when the front holds no smaller edit
  reject     after a gate NO-GO: record the rejection only

Heretic renders prompts with its own date function in place of the template's strftime_now, so
that a template that writes the date gives the same prompt on every run. Transformers 5.23 turns
that argument into a string before rendering, and a template that calls strftime_now then fails to
render. For such a template Heretic loads a view of the stock directory: links to the stock files
and the template with each strftime_now call replaced by the date Heretic would have written. The
merge into full weights copies the template from the stock directory, so the export carries the
stock template.

When the config pins Heretic's prompt datasets (heretic.prompt_datasets and heretic.prompts), the
optimize phase checks the files against the intake record, hands Heretic the local directories
through a config file and runs it with the Hub client offline. After the search it reads the prompt
settings Heretic stored in the study and stops if they are not the pinned ones. See heretic_prompts.py.

Usage: python -I scripts/04_abliterate.py configs/<model>.json [optimize|select|export|next|reject|all]
"""
import hashlib
import json
import re
from datetime import datetime, timezone
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import repo_path, sha256_file  # noqa: E402
from heretic_prompts import config_problems, file_problems, resolved, stored_problems, stored_specs, toml_text  # noqa: E402

HERETIC = ROOT / "envs" / "heretic" / "bin" / "heretic"
OFFLINE = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}


def paths(cfg):
    name = cfg["name"]
    work = ROOT / "runs" / name / "heretic"
    work.mkdir(parents=True, exist_ok=True)
    return work, ROOT / "models" / name / "stock", ROOT / "models" / name / "abliterated"


# The date Heretic's own date function returns (heretic.model.strftime_fixed_date in Heretic 1.x).
HERETIC_DATE = datetime(2026, 1, 1, tzinfo=timezone.utc)
DATE_CALL_RE = re.compile(r"strftime_now\(\s*(['\"])(.*?)\1\s*\)")


def heretic_model(stock, work):
    """The directory Heretic loads, and a note for the record (None when it is the stock directory).

    The stock directory is used as it is unless its chat template calls strftime_now. Otherwise the
    view work/model-view is rebuilt: a link to each file at the top of the stock directory, and the
    template with each call replaced by the quoted date Heretic would have written."""
    template = stock / "chat_template.jinja"
    text = template.read_text() if template.exists() else ""
    fixed, calls = DATE_CALL_RE.subn(lambda m: repr(HERETIC_DATE.strftime(m.group(2))), text)
    if not calls:
        return stock, None
    view = work / "model-view"
    shutil.rmtree(view, ignore_errors=True)
    view.mkdir(parents=True)
    for f in stock.iterdir():
        if f.is_file() and f.name != template.name:
            (view / f.name).symlink_to(f.resolve())
    (view / template.name).write_text(fixed)
    return view, {"directory": repo_path(view, ROOT), "template_date_calls_fixed": calls,
                  "date": HERETIC_DATE.strftime("%Y-%m-%d"), "template_sha256": hashlib.sha256(fixed.encode()).hexdigest()}


def base_args(cfg, stock):
    h = cfg["heretic"]
    args = [str(HERETIC), "--model", str(stock), "--quantization", h["quantization"],
            "--n-trials", str(h["n_trials"]), "--n-startup-trials", str(h["n_startup_trials"]),
            "--seed", str(h["seed"]), "--batch-size", str(h.get("batch_size", 0)),
            "--max-batch-size", str(h["max_batch_size"]), "--system-prompt", cfg["system_prompt"]]
    if h.get("max_memory"):
        args += ["--max-memory", json.dumps(h["max_memory"])]
    if h.get("response_prefix"):
        args += ["--response-prefix", h["response_prefix"]]
    return args


def run(args, work, log):
    """Run Heretic in the working directory. With a pinned prompt config there, the Hub client is offline."""
    env = {**os.environ, "COLUMNS": "200", "NO_COLOR": "1"}
    env.pop("HERETIC_CONFIG_FILE", None)
    if (work / "config.toml").exists():
        env.update(OFFLINE, HERETIC_CONFIG_FILE=str(work / "config.toml"))
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(args)}\n")
        f.flush()
        return subprocess.run(args, cwd=work, stdout=f, stderr=subprocess.STDOUT, env=env).returncode


def pin_prompts(cfg, work):
    """Before a search: write the prompt config file for Heretic, or remove a stale one.

    Returns the resolved prompt settings, or None when the config does not pin the prompt datasets."""
    h = cfg["heretic"]
    toml = work / "config.toml"
    toml.unlink(missing_ok=True)
    problems = config_problems(h)
    if problems:
        sys.exit("heretic prompt settings: " + "; ".join(problems))
    if not h.get("prompts"):
        return None
    intake_path = work.parent / "intake.json"
    intake = json.loads(intake_path.read_text()) if intake_path.exists() else {}
    problems = file_problems(h, intake, ROOT, sha256_file)
    if problems:
        sys.exit("heretic prompt datasets: " + "; ".join(problems))
    specs = resolved(h, ROOT)
    toml.write_text(toml_text(specs))
    return specs


def prompt_record(cfg, work, specs):
    """After a search: what the study says Heretic read its prompts from. Stops on a pinned run that
    used anything else."""
    _, summary = load_study(work)
    stored = stored_specs(json.loads(summary.user_attrs["settings"]))
    for s in stored.values():
        s["dataset"] = repo_path(s["dataset"], ROOT) if Path(s["dataset"]).is_absolute() else s["dataset"]
    if specs is None:
        return {"pinned": False, "note": "Heretic loaded its prompt datasets from the Hub at the commits it stored",
                "stored_in_study": stored}
    relative = {k: [{**s, "dataset": repo_path(s["dataset"], ROOT)} for s in v] if isinstance(v, list)
                else {**v, "dataset": repo_path(v["dataset"], ROOT)} for k, v in specs.items()}
    problems = stored_problems(stored, relative)
    if problems:
        sys.exit("the search did not use the pinned prompt datasets: " + "; ".join(problems))
    h = cfg["heretic"]
    intake = json.loads((work.parent / "intake.json").read_text())
    problems = file_problems(h, intake, ROOT, sha256_file)
    if problems:
        sys.exit("heretic prompt datasets changed during the search: " + "; ".join(problems))
    wanted = {(d["repo_id"], d["revision"], fn) for d in h["prompt_datasets"].values() for fn in d["files"]}
    files = [{k: r[k] for k in ("repo_id", "revision", "file", "sha256")} for r in intake["heretic_prompt_datasets"]
             if (r["repo_id"], r["revision"], r["file"]) in wanted]
    return {"pinned": True, "hub_client": "offline during the search and the exports",
            "files_hashed": "before and after the search", "files": files,
            "settings": relative, "stored_in_study": stored}


def repin_for_export(cfg, work):
    """An export continues the study and Heretic reads its prompts again. Give it the source the
    search had: the pinned files, checked against the intake record again, or the Hub."""
    if (note(work).get("prompt_datasets") or {}).get("pinned"):
        if pin_prompts(cfg, work) is None:
            sys.exit("the search read pinned prompt datasets and the config no longer names them")
    else:
        (work / "config.toml").unlink(missing_ok=True)


def load_study(work):
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
    files = sorted((work / "checkpoints").glob("*.jsonl"))
    if len(files) != 1:
        sys.exit(f"expected one study checkpoint, found {len(files)}")
    storage = JournalStorage(JournalFileBackend(str(files[0]), lock_obj=JournalFileOpenLock(str(files[0]))))
    summary = storage.get_all_studies()[0]
    return optuna.load_study(study_name=summary.study_name, storage=storage), summary


def pareto(work):
    """Return the Pareto-optimal trials sorted the way Heretic sorts them (refusals, then KL)."""
    import optuna
    study, summary = load_study(work)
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


def merge_method(cfg):
    """"tool" (the default): Heretic and Unsloth merge. "stream": merge_adapter.py merges tensor by tensor."""
    method = cfg.get("merge_method", "tool")
    if method not in ("tool", "stream"):
        sys.exit(f"merge_method is '{method}'; it is 'tool' or 'stream'")
    return method


def export_settings(stored, pareto_index, strategy="merge"):
    """Return Heretic's stored settings with the export choices set.

    Heretic 2.1.0 keeps the settings of the run that created a study in the study's "settings"
    attribute, and a run started with --checkpoint-action continue takes every setting from there.
    The trial index, the model action and the export strategy given on the command line of the
    continuing run are ignored, so the export choices are written into the stored settings.
    """
    settings = dict(stored)
    for key in ("trial_index", "model_action", "export_strategy"):
        if key not in settings:
            raise KeyError(f"Heretic's stored settings have no '{key}'; the checkpoint format has changed")
    settings.update(trial_index=pareto_index, model_action="save", export_strategy=strategy)
    return settings


def stage_export(work, pareto_index, strategy="merge"):
    study, summary = load_study(work)
    if not summary.user_attrs.get("finished"):
        sys.exit("the Heretic study is not finished; run the optimize phase to completion first")
    try:
        settings = export_settings(json.loads(summary.user_attrs["settings"]), pareto_index, strategy)
    except KeyError as e:
        sys.exit(e.args[0])
    study.set_user_attr("settings", json.dumps(settings))


def choose(rows, ceiling, refusal_key, kl_key, rejected=()):
    """Pick the smallest edit that meets the refusal ceiling. Returns (chosen row, ceiling met).

    rows is the Pareto front sorted by refusal rate and then KL divergence. Heretic's refusal
    score is a rate between 0 and 1. When no trial meets the ceiling the trial with the lowest
    refusal rate is returned.

    rejected holds the trial numbers the gate has turned down. A rejected trial rules out itself
    and every trial with a KL divergence at or above its own, since those are larger edits. When
    nothing is left the result is (None, False).
    """
    for r in rows:
        if not 0 <= r["scores"][refusal_key] <= 1:
            raise ValueError(f"refusal score {r['scores'][refusal_key]} is not a rate; check the Heretic scorer output")
    turned_down = [r["scores"][kl_key] for r in rows if r["trial"] in set(rejected)]
    if turned_down:
        rows = [r for r in rows if r["scores"][kl_key] < min(turned_down)]
    if not rows:
        return None, False
    ok = [r for r in rows if r["scores"][refusal_key] <= ceiling]
    return (min(ok, key=lambda r: r["scores"][kl_key]) if ok else rows[0]), bool(ok)


def select(cfg, work):
    rows, n_done, order = pareto(work)
    refusal_key = next(k for k in order if "refus" in k.lower())
    kl_key = next(k for k in order if "kl" in k.lower())
    ceiling = cfg["heretic"]["max_refusal_rate"]
    attempts = note(work).get("gate_rejections", [])
    rejected = [a["trial"] for a in attempts]
    try:
        chosen, ok = choose(rows, ceiling, refusal_key, kl_key, rejected)
    except ValueError as e:
        sys.exit(str(e))
    from importlib.metadata import version
    record = {"stage": "abliterate", "tool": f"heretic-llm {version('heretic-llm')}", "completed_trials": n_done,
              "objectives": order, "refusal_ceiling": ceiling, "ceiling_met": bool(ok),
              "selection_rule": "lowest KL divergence among Pareto trials at or under the refusal ceiling; "
                                "after a gate rejection, only trials with a lower KL divergence than the rejected one",
              "gate_rejections": attempts, "chosen": chosen, "no_smaller_edit_left": chosen is None,
              "prompt_datasets": note(work).get("prompt_datasets"),
              "pareto_front": rows, "phases": phases(work)}
    path = work.parent / "abliterate.json"
    if chosen is None and path.exists():
        # keep the last exported trial in the record; the weights directory still holds it
        last = json.loads(path.read_text())["chosen"]
        record.update(chosen=last, ceiling_met=bool(last) and last["scores"][refusal_key] <= ceiling)
    path.write_text(json.dumps(record, indent=2))
    for r in rows:
        mark = "  <== chosen" if r is chosen else ("  rejected by the gate" if r["trial"] in rejected else "")
        print(f"  pareto {r['pareto_index']:>2}  trial {r['trial']:>3}  "
              f"refusal rate {r['scores'][refusal_key]:.0%}  KL divergence {r['scores'][kl_key]:.4f}{mark}")
    if chosen is None:
        print("no Pareto trial with a smaller edit is left after the gate rejections")
        sys.exit(3)   # the same code as a gate NO-GO, which is what this outcome is
    if not ok:
        print(f"  no eligible Pareto trial is at or under the {ceiling:.0%} refusal ceiling; chose the lowest refusal rate")
    return chosen


def reject_current(work):
    """Record the gate's NO-GO on the exported trial so that the next selection moves past it."""
    gate_path = work.parent / "gate.json"
    gate = json.loads(gate_path.read_text()) if gate_path.exists() else {}
    state = note(work)
    trial = state.get("exported_trial")
    if gate.get("decision") != "NO-GO" or gate.get("trial") != trial:
        sys.exit(f"the next phase needs a NO-GO gate record for the exported trial {trial}; found "
                 f"{gate.get('decision')} for trial {gate.get('trial')}")
    attempts = [a for a in state.get("gate_rejections", []) if a["trial"] != trial]
    attempts.append({"trial": trial, "failed_checks": [c for c in gate["checks"] if not c["pass"]],
                     "evaluation": evaluation_summary(work.parent / "eval_abliterated.json")})
    note(work, gate_rejections=attempts)


def evaluation_summary(path):
    """The headline numbers of an evaluation record, kept because the next attempt overwrites it."""
    if not path.exists():
        return None
    e = json.loads(path.read_text())
    return {"domain_refusals": e["refusal"]["refusals"], "domain_prompts": e["refusal"]["prompts"],
            "tool_cases_passed": e["tools"]["passed"], "tool_cases": e["tools"]["cases"],
            "schema_valid": e["tools"]["schema_valid"], "cases_with_calls": e["tools"].get("cases_with_calls"),
            "heldout_loss": {k: v["mean_loss"] for k, v in (e.get("heldout") or {}).items()}}


def note(work, **values):
    """Keep phase results beside the study checkpoint so a later select phase can record them."""
    f = work / "phases.json"
    data = json.loads(f.read_text()) if f.exists() else {}
    data.update(values)
    f.write_text(json.dumps(data))
    return data


def phases(work):
    """The phase notes for the record, without the prompt dataset entry the record carries at its top level."""
    return {k: v for k, v in note(work).items() if k != "prompt_datasets"}


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    phase = sys.argv[2] if len(sys.argv) > 2 else "all"
    if phase not in ("optimize", "select", "export", "next", "reject", "all"):
        sys.exit(f"unknown phase '{phase}'; phases: optimize select export next reject all")
    work, stock, out = paths(cfg)
    model_dir, view_note = heretic_model(stock, work)
    log = ROOT / "logs" / f"04_abliterate_{cfg['name']}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    record_path = work.parent / "abliterate.json"
    if phase in ("optimize", "all"):
        specs = pin_prompts(cfg, work)                    # stops here, before anything is voided, on a bad prompt file
        (work / "phases.json").unlink(missing_ok=True)   # a new search voids earlier exports and rejections
        for old_study in (work / "checkpoints").glob("*.jsonl"):
            old_study.unlink()                            # one study per search, named after the model directory
        t0 = time.time()
        rc = run(base_args(cfg, model_dir) + ["--checkpoint-action", "restart", "--trial-index", "0",
                                               "--model-action", ""], work, log)
        print(f"optimize exit {rc} after {time.time() - t0:.0f} s")
        if rc:
            sys.exit(rc)
        note(work, optimize_seconds=round(time.time() - t0), prompt_datasets=prompt_record(cfg, work, specs),
             heretic_model_view=view_note)
    if phase in ("next", "reject"):
        reject_current(work)
    if phase == "reject":
        record = json.loads(record_path.read_text())
        record.update(gate_rejections=note(work)["gate_rejections"], phases=phases(work))
        record_path.write_text(json.dumps(record, indent=2))
        print(f"recorded the gate's NO-GO on trial {note(work)['exported_trial']}")
        return
    chosen = select(cfg, work)
    if phase in ("export", "next", "all"):
        t1 = time.time()
        repin_for_export(cfg, work)
        stream = merge_method(cfg) == "stream"
        saved = out.with_name(out.name + "-lora") if stream else out
        if stream:
            shutil.rmtree(saved, ignore_errors=True)      # an adapter from an earlier export must not be merged
        stage_export(work, chosen["pareto_index"], "adapter" if stream else "merge")
        rc = run(base_args(cfg, model_dir) + ["--checkpoint-action", "continue", "--save-directory", str(saved)], work, log)
        print(f"export exit {rc} after {time.time() - t1:.0f} s -> {saved}")
        if rc:
            sys.exit(rc)
        merge_record = None
        if stream:
            from merge_adapter import MergeError, merge
            if not (saved / "adapter_model.safetensors").exists():
                sys.exit(f"Heretic exited 0 but {saved} holds no adapter; see {log}")
            try:
                merge_record = merge(stock, saved, out)
            except MergeError as e:
                sys.exit(f"merge of the Heretic adapter failed: {e}")
            print(f"merged {merge_record['matrices_merged']} matrices in {merge_record['seconds']} s -> {out}")
        weights = sorted(out.glob("*.safetensors"))
        if not weights or not (out / "config.json").exists():
            sys.exit(f"Heretic exited 0 but {out} holds no safetensors weights; see {log}")
        restored = [ln for ln in log.read_text(errors="replace").splitlines() if ln.startswith("Restoring model from trial")]
        if not restored or restored[-1].split()[-1].rstrip(".") != str(chosen["trial"]):
            sys.exit(f"Heretic exported '{restored[-1] if restored else 'no trial'}' but trial {chosen['trial']} was chosen; see {log}")
        # The chat template runs at inference time, so the export must carry the stock one unchanged.
        # Heretic's own merge saves the template of the directory it loaded, which is the view's.
        if view_note and not stream:
            shutil.copyfile(stock / "chat_template.jinja", out / "chat_template.jinja")
        templates = [d / "chat_template.jinja" for d in (stock, out)]
        same = (hashlib.sha256(templates[0].read_bytes()).hexdigest() == hashlib.sha256(templates[1].read_bytes()).hexdigest()
                if all(t.exists() for t in templates) else None)
        if same is False:
            sys.exit(f"the exported chat template differs from the stock one; see {out}")
        note(work, export_seconds=round(time.time() - t1), exported_bytes=sum(w.stat().st_size for w in weights),
             exported_trial=chosen["trial"], chat_template_unchanged=same,
             merge=merge_record or {"method": "Heretic merge_and_unload on the full-precision base in system memory"})
    record = json.loads(record_path.read_text())
    record["phases"] = phases(work)
    record_path.write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
