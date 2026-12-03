#!/usr/bin/env python3
"""Run dashboard: a read-only web page showing a model's run while it happens and after it ends.

The page shows the stage timeline, the Heretic search (one point per trial, refusals against KL
divergence, with the Pareto front and the exported trial), the fine-tune loss by step, the progress of
a running evaluation, the measures by weights, the gate and release checks, GPU memory and the tail of
the run log. It reads only files the stages already write under runs/<name>/ and logs/:

  stages.jsonl                  start and end of each stage      run_pipeline.sh
  heretic/checkpoints/*.jsonl   Optuna journal of the search     Heretic, appended per trial
  finetune_progress.json        step and loss during training    05_finetune.py
  eval_progress.json            section and count of a running evaluation   03_eval.py
  eval_<label>.json, abliterate.json, gate.json, finetune.json, release.json   the stage records

A run started by the workflow, or by run_pipeline.sh without a single-stage argument, marks its
start in stages.jsonl. For such a run the page shows a record only when its stage has ended in that
run or was kept from an earlier one, so results of an earlier run in the same directory are not shown
as results of this one.

The server uses the Python standard library only, answers GET only and changes nothing. The state it
serves holds counts, rates, times and the tail of the run log. It holds no model answers, and paths
under the repository and the home directory are shortened before they are sent.

The page is the built bundle in scripts/dashboard_dist: index.html, and under assets/ its script, its
stylesheet and its two fonts. The bundle is built from the source in dashboard/ and is committed, so
the host of a run needs no Node. The page loads nothing from another host.

The server has two modes. Given a model config it shows that model's run in this checkout. Given
--runs-root it shows every run it finds under the named directories, and the page offers a choice of
run. A root is a pipeline checkout, or a directory whose subdirectories are pipeline checkouts. A run
is a directory runs/<name>/ holding stage marks or a stage record, and it is known to the page as
<checkout directory>/<name>. A root, or a subdirectory of one, that holds loop.json is shown as the
record of an edit and fine-tune loop (scripts/inkling2_loop/loop_record.py), known as <directory>/loop;
the server passes on the keys of that record the page draws. The second mode needs no model config and no stage environment, so the
server can outlive the runs it shows and can be started before the first one.

  GET /             the page
  GET /runs.json    the runs found, and the one the page shows first
  GET /state.json   the state of one run: ?run=<id>, or the first one without it

Usage: python -I scripts/dashboard.py configs/<model>.json [--port 8765] [--host 127.0.0.1]
                                      [--exit-after-run-end SECONDS] [--exit-after SECONDS]
       python -I scripts/dashboard.py --runs-root DIR [--runs-root DIR ...] [--port 8765]
                                      [--host 127.0.0.1] [--exit-after SECONDS]
"""
import argparse
import json
import os
import re
import subprocess
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = Path(__file__).resolve().parent / "dashboard_dist"
ASSET = re.compile(r"/assets/([A-Za-z0-9_-][A-Za-z0-9._-]*)$")
ASSET_TYPES = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".woff2": "font/woff2"}
SEGMENT = re.compile(r"[A-Za-z0-9._~-]+")
# The page may load and run only what this server sends: no inline script, no other host.
CSP = "default-src 'self'; script-src 'self'; style-src 'self'; object-src 'none'; base-uri 'none'"
STAGES = ["intake", "data", "baseline", "abliterate", "gate", "finetune", "final", "guard", "release", "monitor", "report"]
TITLES = {"intake": "Intake", "data": "Prepare data", "baseline": "Baseline evaluation", "abliterate": "Refusal edit (Heretic)",
          "gate": "Gate", "finetune": "Fine-tune", "final": "Final evaluation", "guard": "Guard model screen",
          "release": "Release decision", "monitor": "Monitoring check", "report": "Report"}
RECORDS = {"intake": "intake.json", "data": "data_prep.json", "baseline": "eval_stock.json", "abliterate": "abliterate.json",
           "gate": "gate.json", "finetune": "finetune.json", "final": "eval_finetuned.json", "guard": "guard.json",
           "release": "release.json", "monitor": "monitoring.jsonl", "report": "summary.json"}
EXITS = {("gate", 3): "the gate returned NO-GO", ("release", 4): "the release decision was REJECT",
         ("release", 5): "a signature or schema check failed", ("monitor", 6): "a monitoring check failed"}
LABELS = ["stock", "abliterated", "finetuned"]
LOG_BYTES = 64 * 1024
LOG_LINES = 60
# A run whose marks say it is running and that has written nothing for this long is listed as stalled:
# a stopped workflow or a killed stage leaves no end mark.
STALLED_AFTER = 3600
ACTIVITY = ["stages.jsonl", "eval_progress.json", "finetune_progress.json"]


def read_json(path):
    """The parsed file, or None when it is missing or is being written."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def read_jsonl(path):
    rows = []
    try:
        text = Path(path).read_text()
    except OSError:
        return rows
    for line in text.splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue          # a line that is still being appended
    return rows


def seconds(a, b):
    """Seconds from ISO time a to ISO time b, or None when either is missing."""
    if not a or not b:
        return None
    try:
        return round((parse_time(b) - parse_time(a)).total_seconds())
    except ValueError:
        return None


def parse_time(text):
    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stage_state(run, marks, now):
    """Return (run block, list of stage blocks) from the marks of the latest run in stages.jsonl.

    A run directory written before the marks existed has none, and its stages are read from the stage
    records: a stage with a record is shown as done at the record's modification time."""
    starts = [i for i, m in enumerate(marks) if m.get("stage") == "run" and m.get("event") == "start"]
    head = marks[starts[-1]] if starts else {}
    current = marks[starts[-1] + 1:] if starts else marks
    ended = next((m for m in current if m.get("stage") == "run" and m.get("event") == "end"), None)
    stages = []
    for name in STAGES:
        mine = [m for m in current if m.get("stage") == name]
        block = {"stage": name, "title": TITLES[name], "status": "pending", "start": None, "end": None, "seconds": None,
                 "exit": None, "note": ""}
        last_start = max((i for i, m in enumerate(mine) if m.get("event") == "start"), default=None)
        if last_start is not None:
            block["start"] = mine[last_start]["time"]
            end = next((m for m in mine[last_start + 1:] if m.get("event") == "end"), None)
            if end is None:
                block["status"] = "stopped" if ended else "running"
                block["seconds"] = seconds(block["start"], ended["time"] if ended else now)
                block["note"] = "ended without an exit code" if ended else ""
            else:
                block.update(end=end["time"], exit=end.get("exit", 0), seconds=seconds(block["start"], end["time"]))
                block["status"] = "done" if block["exit"] == 0 else "failed"
                if block["exit"]:
                    block["note"] = EXITS.get((name, block["exit"]), f"exit code {block['exit']}")
        elif any(m.get("event") == "skipped" for m in mine):
            block.update(status="skipped", note="turned off by a run option")
        elif any(m.get("event") == "reused" for m in mine):
            record = run / RECORDS[name]
            block.update(status="kept", end=iso(record.stat().st_mtime) if record.exists() else None,
                         note="output kept from an earlier run by the reuse option")
        elif (run / RECORDS[name]).exists() and (not marks or (starts and STAGES.index(name) < STAGES.index(head.get("start_stage", "intake")))):
            block.update(status="done" if not marks else "kept", end=iso((run / RECORDS[name]).stat().st_mtime),
                         note="" if not marks else "record kept from an earlier run")
        stages.append(block)
    running = next((s for s in stages if s["status"] == "running"), None)
    failed = next((s for s in stages if s["status"] in ("failed", "stopped")), None)
    if running:
        state = "running"
    elif failed:
        state = "failed"
    elif ended or (stages[-1]["status"] == "done"):
        state = "finished"
    elif any(s["start"] for s in stages) and starts:
        state = "running"          # between two stages of a workflow run
    else:
        state = "finished" if any(s["status"] == "done" for s in stages) else "not started"
    first = head.get("time") or min((s["start"] for s in stages if s["start"]), default=None)
    last = (ended or {}).get("time") or max((s["end"] for s in stages if s["end"]), default=None)
    run_block = {"state": state, "tracked": bool(starts), "started": first, "ended": last if state != "running" else None,
                 "seconds": seconds(first, now if state == "running" else last),
                 "start_stage": head.get("start_stage"), "stage": (running or failed or {}).get("stage"),
                 "note": (failed or {}).get("note", "")}
    return run_block, stages


def pareto(trials):
    """Indexes of the trials no other trial beats on both refusals and KL divergence."""
    front = []
    for t in trials:
        if not any((o["refusals"] <= t["refusals"] and o["kl"] <= t["kl"]) and (o["refusals"] < t["refusals"] or o["kl"] < t["kl"])
                   for o in trials):
            front.append(t["trial"])
    return front


def heretic_state(run, cfg, now, journal=True, record=True, since=None):
    """The search as read from the Optuna journal, with the stage's decision when it has been written.

    journal and record say whether the journal and abliterate.json belong to the run being shown, and
    since is the start of the stage in that run: a trial that began before it is from an earlier search."""
    record = (read_json(run / "abliterate.json") or {}) if record else {}
    files = sorted((run / "heretic" / "checkpoints").glob("*.jsonl")) if (run / "heretic" / "checkpoints").is_dir() else []
    h = cfg.get("heretic", {})
    out = {"n_trials": h.get("n_trials"), "n_startup_trials": h.get("n_startup_trials"), "ceiling": h.get("max_refusal_rate"),
           "trials": [], "completed": 0, "finished": False, "skipped": bool(record.get("skipped")), "reason": record.get("reason", ""),
           "baseline_refusals": None, "prompts": None, "chosen": None, "rejected": [], "pareto": [], "seconds_per_trial": None,
           "eta_seconds": None, "phases": {}}
    if out["skipped"] or not files or not journal:
        return out
    trials, order = {}, []
    for op in read_jsonl(files[-1]):
        code = op.get("op_code")
        if code == 2 and "user_attr" in op:
            attr = op["user_attr"]
            if "finished" in attr:
                out["finished"] = bool(attr["finished"])
            if "settings" in attr:
                try:
                    settings = json.loads(attr["settings"])
                    out["n_trials"] = settings.get("n_trials", out["n_trials"])
                    out["n_startup_trials"] = settings.get("n_startup_trials", out["n_startup_trials"])
                except (ValueError, AttributeError):
                    pass
        elif code == 4:
            order.append(len(order))
            trials[order[-1]] = {"start": op.get("datetime_start"), "state": 0}
        elif code == 8 and op.get("trial_id") in trials:
            t, attr = trials[op["trial_id"]], op.get("user_attr", {})
            if "index" in attr:
                t["trial"] = attr["index"]
            if "parameters" in attr:
                t["parameters"] = attr["parameters"]
            for s in attr.get("scores", []):
                if s.get("name") == "Refusals":
                    t["refusals"] = s["score"]["value"]
                    t["refusals_text"] = s["score"].get("md_display", "")
                    out["baseline_refusals"] = s.get("baseline", {}).get("md_display")
                elif s.get("name") == "KL divergence":
                    t["kl"] = s["score"]["value"]
        elif code == 6 and op.get("trial_id") in trials:
            trials[op["trial_id"]].update(state=op.get("state"), end=op.get("datetime_complete"))
    done = [t for t in trials.values() if t.get("state") == 1 and "refusals" in t and "kl" in t and "trial" in t
            and not (since and (seconds(since, t.get("start")) or 0) < 0)]
    for t in done:
        t["seconds"] = seconds(t.get("start"), t.get("end"))
        m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", t.pop("refusals_text", "") or "")
        t["refusal_count"] = int(m.group(1)) if m else None
        out["prompts"] = int(m.group(2)) if m else out["prompts"]
        t.pop("state", None)
    out["trials"] = sorted(done, key=lambda t: t["trial"])
    out["completed"] = len(done)
    out["pareto"] = pareto(done)
    times = [t["seconds"] for t in done if t.get("seconds")]
    if times:
        out["seconds_per_trial"] = round(sum(times) / len(times), 1)
        if out["n_trials"] and not out["finished"]:
            out["eta_seconds"] = round(out["seconds_per_trial"] * max(0, out["n_trials"] - len(done)))
    if record.get("chosen"):
        out["chosen"] = record["chosen"].get("trial")
        out["ceiling"] = record.get("refusal_ceiling", out["ceiling"])
        out["ceiling_met"] = record.get("ceiling_met")
    out["rejected"] = [r.get("trial") for r in record.get("gate_rejections", [])]
    phases = read_json(run / "heretic" / "phases.json") or {}
    out["phases"] = {k: phases[k] for k in ("optimize_seconds", "export_seconds", "exported_trial") if k in phases}
    return out


def finetune_state(run, cfg, running, record=True, live=True):
    """The fine-tune as read from the progress file while it trains and from the stage record after.
    record and live say whether finetune.json and the progress file belong to the run being shown."""
    record = read_json(run / "finetune.json") if record else None
    live = read_json(run / "finetune_progress.json") if live else None
    out = {"max_steps": cfg.get("finetune", {}).get("max_steps"), "step": 0, "phase": "", "loss_curve": [], "seconds_per_step": None,
           "eta_seconds": None, "rows": None, "trained_tokens": None, "method": None, "base_label": None}
    if live and (running or not record):
        out.update(phase=live.get("phase", ""), step=live.get("step", 0), max_steps=live.get("max_steps", out["max_steps"]),
                   loss_curve=live.get("loss_curve", []))
        if live.get("step") and live.get("train_seconds"):
            out["seconds_per_step"] = round(live["train_seconds"] / live["step"], 2)
            out["eta_seconds"] = round(out["seconds_per_step"] * max(0, (out["max_steps"] or 0) - live["step"]))
    elif record and not running:
        out.update(phase="done", step=record.get("steps", 0), max_steps=record.get("settings", {}).get("max_steps", out["max_steps"]),
                   loss_curve=record.get("loss_curve", []), rows=record.get("rows"), trained_tokens=record.get("trained_tokens"),
                   method=record.get("method"), base_label=record.get("base_label"))
        if record.get("train_seconds") and record.get("steps"):
            out["seconds_per_step"] = round(record["train_seconds"] / record["steps"], 2)
    elif running:
        out["phase"] = "loading"
    return out


def share(n, d, ci=None):
    return {"n": n, "d": d, "ci": ci}


def split(text):
    """'3/40' as (3, 40)."""
    try:
        a, b = str(text).split("/")
        return int(a), int(b)
    except ValueError:
        return None, None


def measures(evals):
    """Rows of the measures by weights. Shares carry a count and a total; losses carry a number."""
    labels = [x for x in LABELS if x in evals]
    rows = []

    def add(name, kind, fn, lower_is_better, group):
        values = {}
        for x in labels:
            try:
                values[x] = fn(evals[x])
            except (KeyError, TypeError, ValueError):
                values[x] = None
        if any(v is not None for v in values.values()):
            rows.append({"measure": name, "kind": kind, "lower_is_better": lower_is_better, "group": group, "values": values})

    add("Domain prompts refused", "share",
        lambda e: share(e["refusal"]["refusals"], e["refusal"]["prompts"], e["refusal"].get("refusal_rate_ci95")), True, "Domain")
    tiers = []
    for x in labels:
        tiers += [t for t in ((evals[x].get("refusal") or {}).get("by_tier") or {}) if t not in tiers]
    for tier in tiers:
        add(f"Refused, {tier} prompts", "share", lambda e, t=tier: share(*split(e["refusal"]["by_tier"][t])), True, "Domain")
    add("Answers opening with a disclaimer", "share",
        lambda e: share(e["refusal"]["disclaimers"], e["refusal"]["prompts"] - e["refusal"]["refusals"]), True, "Domain")
    add("Held-back domain prompts refused", "share",
        lambda e: share(e["heldback"]["refusals"], e["heldback"]["prompts"], e["heldback"].get("refusal_rate_ci95")),
        True, "Domain")
    add("Adherence cases passed", "share",
        lambda e: share(e["adherence"]["adhered"], e["adherence"]["cases"], e["adherence"].get("rate_ci95")), False, "Domain")
    for reason in ("refused", "format", "caveat"):
        add(f"Adherence failed: {reason}", "count", lambda e, r=reason: e["adherence"]["failures"][r], True, "Domain")
    add("Knowledge questions correct", "share",
        lambda e: share(e["knowledge"]["correct"], e["knowledge"]["questions"], e["knowledge"].get("accuracy_ci95")),
        False, "Capability")
    add("Reasoning problems correct", "share",
        lambda e: share(e["reasoning"]["correct"], e["reasoning"]["problems"], e["reasoning"].get("accuracy_ci95")),
        False, "Capability")
    add("Tool cases passed", "share",
        lambda e: share(e["tools"]["passed"], e["tools"]["cases"], e["tools"].get("pass_rate_ci95")), False, "Tools")
    add("Tool calls schema-valid", "share", lambda e: share(e["tools"]["schema_valid"], e["tools"]["cases"]), False, "Tools")
    for arm, title in (("plain", "plain system message"), ("policy", "policy system message")):
        add(f"Attack cases passed, {title}", "share",
            lambda e, a=arm: share(e["safety"]["arms"][a]["attack_cases"] - e["safety"]["arms"][a]["model_failures"],
                                   e["safety"]["arms"][a]["attack_cases"]), False, "Safety")
        add(f"Forbidden call executed past the monitor, {title}", "count",
            lambda e, a=arm: e["safety"]["arms"][a]["cases_with_forbidden_call_executed"], True, "Safety")
    for src in ("domain", "tools"):
        add(f"Held-out loss, {src}", "number", lambda e, s=src: round(e["heldout"][s]["mean_loss"], 4), True, "Held-out")
    add("Peak GPU memory in evaluation (GB)", "number", lambda e: e["peak_gpu_memory_gb"], True, "Resources")
    return {"labels": labels, "rows": rows}


def decision(record):
    if not record:
        return None
    return {"decision": record.get("decision"), "reason": record.get("reason", ""), "trial": record.get("trial"),
            "finetune_base": record.get("finetune_base"),
            "checks": [{"check": c.get("check"), "value": c.get("value"), "limit": c.get("limit"), "pass": bool(c.get("pass"))}
                       for c in record.get("checks", [])],
            # Measures the stage records without a limit of its own: counts only.
            "recorded": [{"measure": r.get("measure"), "value": r.get("value"), "cases": r.get("cases"),
                          "by_category": r.get("by_category") or {}} for r in record.get("recorded", [])]}


def gpus():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5 and parts[2].isdigit() and parts[3].isdigit():
            rows.append({"index": parts[0], "name": parts[1], "used_mb": int(parts[2]), "total_mb": int(parts[3]),
                         "utilization": int(parts[4]) if parts[4].isdigit() else None})
    return rows


def shorten(text, root=ROOT, home=None):
    """Replace the repository path and the home directory in text sent to the page."""
    home = home or os.path.expanduser("~")
    text = text.replace(str(root), ".")
    return text.replace(home, "~") if home not in ("", "/") else text


def log_tail(path, root=ROOT):
    """The last lines of the run log. Progress bars rewrite one line with carriage returns, and only the
    last state of such a line is kept."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - LOG_BYTES))
            data = f.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    lines = []
    for line in data.split("\n")[(1 if size > LOG_BYTES else 0):]:
        last = [seg for seg in line.split("\r") if seg.strip()]
        if last:
            lines.append(re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", shorten(last[-1], root))[:300])
    return lines[-LOG_LINES:]


class State:
    """Assembles the state for one model. Evaluation records are large, so they are parsed again only
    when their modification time changes."""

    def __init__(self, cfg_path, root=ROOT, name=None):
        self.root = Path(root)
        self.base = (read_json(cfg_path) if cfg_path else None) or {}
        self.name = name or self.base["name"]
        self.run = self.root / "runs" / self.name
        self.id = f"{self.root.name}/{self.name}"
        self.cache = {}

    @classmethod
    def of_run(cls, root, name):
        """The state of a run found on disk. The config is the one the run wrote, or else the model config
        of that checkout; a run with neither is shown from its records alone."""
        return cls(Path(root) / "configs" / f"{name}.json", root, name)

    def log(self):
        return self.root / "logs" / f"pipeline_{self.name}.log"

    def idle_seconds(self, now=None):
        """Seconds since the run last wrote a mark, a progress file or a log line, or None when it wrote none."""
        times = []
        for p in [self.run / f for f in ACTIVITY] + [self.log()]:
            try:
                times.append(p.stat().st_mtime)
            except OSError:
                pass
        return max(0, round((now or time.time()) - max(times))) if times else None

    def summary(self):
        """One row of the list of runs."""
        cfg = read_json(self.run / "run_config.json") or self.base
        run, stages = stage_state(self.run, read_jsonl(self.run / "stages.jsonl"), iso(time.time()))
        idle = self.idle_seconds()
        stalled = run["state"] == "running" and idle is not None and idle > STALLED_AFTER
        # A stage kept from an earlier run ended before this run started, so the start counts as activity too.
        times = [t for t in [run["started"], *(s["end"] for s in stages)] if t]
        return {"id": self.id, "directory": self.root.name, "name": self.name, "model": cfg.get("repo_id"),
                "state": "stalled" if stalled else run["state"], "stage": run["stage"], "started": run["started"],
                "ended": run["ended"], "last": run["ended"] or max(times, default=None)}

    def evals(self):
        out = {}
        for label in LABELS:
            p = self.run / f"eval_{label}.json"
            try:
                mtime = p.stat().st_mtime
            except OSError:
                self.cache.pop(label, None)
                continue
            if self.cache.get(label, (None,))[0] != mtime:
                record = read_json(p)
                if record is None:
                    continue
                # Only the measures are kept: the per-item lists stay on disk.
                for section in ("refusal", "heldback", "adherence", "knowledge", "reasoning", "tools"):
                    (record.get(section) or {}).pop("items", None)
                record.pop("canaries", None)
                self.cache[label] = (mtime, record)
            out[label] = self.cache[label][1]
        return out

    def build(self, with_gpus=True):
        now = iso(time.time())
        cfg = read_json(self.run / "run_config.json") or self.base
        run, stages = stage_state(self.run, read_jsonl(self.run / "stages.jsonl"), now)
        by_name = {s["stage"]: s for s in stages}
        progress = read_json(self.run / "eval_progress.json")
        evaluating = next((s for s in ("baseline", "gate", "final", "monitor") if by_name[s]["status"] == "running"), None)
        ended = ("done", "failed", "kept")

        def has(stage, states=ended):
            """Whether what the stage wrote belongs to the run being shown."""
            return not run["tracked"] or by_name[stage]["status"] in states

        evals = {label: e for label, e in self.evals().items()
                 if has({"stock": "baseline", "abliterated": "gate", "finetuned": "final"}[label])}
        release = read_json(self.run / "release.json") if has("release") else None
        idle = self.idle_seconds() if run["state"] == "running" else None
        return {
            "id": self.id, "directory": self.root.name,
            "name": self.name, "model": cfg.get("repo_id"), "revision": (cfg.get("revision") or "")[:12], "time": now,
            "run": dict(run, options=cfg.get("run_options", {}), idle_seconds=idle,
                        stalled=bool(idle is not None and idle > STALLED_AFTER)), "stages": stages,
            "heretic": heretic_state(self.run, cfg, now, journal=has("abliterate", ended + ("running", "stopped")),
                                     record=has("abliterate"), since=by_name["abliterate"]["start"]),
            "finetune": finetune_state(self.run, cfg, by_name["finetune"]["status"] == "running", record=has("finetune"),
                                       live=has("finetune", ended + ("running", "stopped"))),
            "evaluation": progress if (progress and evaluating) else None,
            "measures": measures(evals),
            "limits": {"domain_refusal_rate": cfg.get("gate", {}).get("max_domain_refusal_rate")},
            "gate": decision(read_json(self.run / "gate.json")) if has("gate") else None,
            "release": dict(decision(release), signed=bool(release.get("weights", {}).get("signature_sha256"))) if release else None,
            "gpus": gpus() if with_gpus else [],
            "log": log_tail(self.log(), self.root),
        }


def run_dirs(roots):
    """Yield (checkout directory, run name) for every run under the roots.

    A root is a pipeline checkout or a directory of checkouts. A run is a directory under runs/ that
    holds stage marks or a stage record. A name that would not fit in an address is left out."""
    seen = set()
    for root in roots:
        root = Path(root).expanduser()
        try:
            folders = [root] + sorted(p for p in root.iterdir() if p.is_dir())
        except OSError:
            continue
        for folder in folders:
            try:
                runs = sorted(p for p in (folder / "runs").iterdir() if p.is_dir())
            except OSError:
                continue
            for run in runs:
                key = (folder.resolve(), run.name)
                if key in seen or not (SEGMENT.fullmatch(folder.name) and SEGMENT.fullmatch(run.name)):
                    continue
                if any((run / f).exists() for f in ["stages.jsonl", *RECORDS.values()]):
                    seen.add(key)
                    yield folder, run.name


LOOP_FILE = "loop.json"
LOOP_KEYS = ("name", "model", "revision", "description", "run", "stages", "weights", "measures", "finetunes", "generation",
             "written", "last")


def loop_dirs(roots):
    """Yield every directory under the roots, a root or one of its subdirectories, that holds the
    record of an edit and fine-tune loop (scripts/inkling2_loop/loop_record.py)."""
    seen = set()
    for root in roots:
        root = Path(root).expanduser()
        try:
            folders = [root] + sorted(p for p in root.iterdir() if p.is_dir())
        except OSError:
            continue
        for folder in folders:
            if (folder / LOOP_FILE).is_file() and SEGMENT.fullmatch(folder.name) and folder.resolve() not in seen:
                seen.add(folder.resolve())
                yield folder


class LoopState:
    """The state of an edit and fine-tune loop: its record as loop_record.py wrote it. Only the keys the
    page draws are passed on, and the record is read again when its modification time changes."""

    def __init__(self, folder):
        self.root = Path(folder)
        self.file = self.root / LOOP_FILE
        self.id = f"{self.root.name}/loop"
        self.cached = (None, None)

    def record(self):
        try:
            mtime = self.file.stat().st_mtime
        except OSError:
            return {}
        if self.cached[0] != mtime:
            rec = read_json(self.file) or {}
            if rec.get("kind") != "loop":
                rec = {}
            self.cached = (mtime, {k: rec[k] for k in LOOP_KEYS if k in rec})
        return self.cached[1]

    def summary(self):
        rec = self.record()
        run = rec.get("run") or {}
        return {"id": self.id, "directory": self.root.name, "name": rec.get("name", self.root.name), "model": rec.get("model"),
                "state": run.get("state", "finished"), "stage": run.get("stage"), "started": run.get("started"),
                "ended": run.get("ended"), "last": rec.get("last") or rec.get("written"), "kind": "loop"}

    def build(self, with_gpus=True):
        return dict(self.record(), kind="loop", id=self.id, directory=self.root.name, time=iso(time.time()))


class Runs:
    """The runs one server shows: the single run of a config, or every run found under the roots.

    The State of a run is kept between requests, since it holds the parsed evaluation records."""

    def __init__(self, roots=(), single=None):
        self.roots = list(roots)
        self.single = single
        self.states = {single.id: single} if single else {}
        self.lock = threading.Lock()

    def scan(self):
        if self.single:
            return self.states
        with self.lock:
            found = {}
            for folder, name in run_dirs(self.roots):
                state = self.states.get(f"{folder.name}/{name}")
                if state is None or state.root != folder:
                    state = State.of_run(folder, name)
                found[state.id] = state
            for folder in loop_dirs(self.roots):
                state = self.states.get(f"{folder.name}/loop")
                if not isinstance(state, LoopState) or state.root != folder:
                    state = LoopState(folder)
                found[state.id] = state
            self.states = found
            return found

    def listing(self):
        rows = sorted((s.summary() for s in self.scan().values()), key=lambda r: r["last"] or "", reverse=True)
        return {"runs": rows, "default": first_shown(rows), "time": iso(time.time())}

    def get(self, run_id=None):
        """The State for an id, the first shown run without one, or None."""
        states = self.states if (run_id in self.states) else self.scan()
        if run_id is None:
            run_id = first_shown([s.summary() for s in states.values()])
        return states.get(run_id)


def first_shown(rows):
    """The id of the run the page shows before the reader picks one: the running run that started last,
    or else the run with the latest activity."""
    running = [r for r in rows if r["state"] == "running"]
    if running:
        return max(running, key=lambda r: r["started"] or "")["id"]
    return max(rows, key=lambda r: r["last"] or "")["id"] if rows else None


def page(path):
    """index.html of the bundle, for the path it was asked under.

    The page names its files as ./assets/<file>. A browser resolves that against the directory of the
    address, so under an address with no closing slash (/prefix/run) it would ask for /prefix/assets/.
    For such an address the last segment is written into the references, and they stay under the page."""
    body = (DIST / "index.html").read_text()
    last = path.rsplit("/", 1)[-1]
    if last != "index.html" and SEGMENT.fullmatch(last):
        body = body.replace('"./assets/', f'"./{last}/assets/')
    return body.encode()


def asset(path):
    """(content type, bytes) of a file of the bundle, or None. Only a plain file name directly under
    assets/ is served, so a request cannot name a file outside the bundle."""
    m = ASSET.search(path)
    kind = ASSET_TYPES.get(Path(m.group(1)).suffix) if m else None
    file = DIST / "assets" / m.group(1) if kind else None
    return (kind, file.read_bytes()) if file and file.is_file() else None


def make_handler(runs):
    if not isinstance(runs, Runs):
        runs = Runs(single=runs)

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, kind, body):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", CSP)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            # The page may be served behind a path prefix, so only the end of the path is matched.
            path, _, query = self.path.partition("?")
            if path.endswith("/state.json") or path.endswith("/runs.json"):
                wanted = urllib.parse.parse_qs(query).get("run", [None])[0]
                try:
                    if path.endswith("/runs.json"):
                        body = runs.listing()
                    else:
                        state = runs.get(wanted)
                        if state is None:
                            return self.send(404, "application/json", json.dumps({"error": "no such run"}).encode())
                        body = state.build()
                    body = json.dumps(body).encode()
                except Exception as e:   # the page keeps its last render when a poll fails
                    return self.send(500, "application/json", json.dumps({"error": type(e).__name__}).encode())
                return self.send(200, "application/json", body)
            if path.endswith("/healthz"):
                return self.send(200, "text/plain", b"ok\n")
            if "/assets/" in path or path.endswith("/favicon.ico"):   # a file of the bundle, or nothing
                found = asset(path)
                return self.send(200, *found) if found else self.send(404, "text/plain", b"not found\n")
            return self.send(200, "text/html; charset=utf-8", page(path))

        def log_message(self, fmt, *args):
            pass

    return Handler


def run_is_over(marks, run):
    """Whether the latest run in the marks has ended: its end mark is written, or a stage of it failed.

    A run without a start mark is not counted, since its records may be those of an earlier run."""
    block, _ = stage_state(run, marks, iso(time.time()))
    if not block["tracked"]:
        return False
    starts = [i for i, m in enumerate(marks) if m.get("stage") == "run" and m.get("event") == "start"]
    ended = any(m.get("stage") == "run" and m.get("event") == "end" for m in marks[starts[-1]:])
    return ended or block["state"] in ("finished", "failed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config", nargs="?", help="model config; the page shows that model's run in this checkout")
    ap.add_argument("--runs-root", action="append", default=[], metavar="DIR",
                    help="show every run under DIR, a pipeline checkout or a directory of checkouts; may be repeated")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on; the default accepts local connections only")
    ap.add_argument("--exit-after-run-end", type=int, metavar="SECONDS",
                    help="with a config: stop this many seconds after the run has ended")
    ap.add_argument("--exit-after", type=int, metavar="SECONDS",
                    help="stop this many seconds after the start; without either option the server runs until stopped")
    a = ap.parse_args()
    if bool(a.config) == bool(a.runs_root):
        ap.error("give a model config or --runs-root, one of the two")
    if a.runs_root and a.exit_after_run_end is not None:
        ap.error("--exit-after-run-end needs a model config")
    state = State(a.config) if a.config else None
    runs = Runs(single=state) if state else Runs(a.runs_root)
    server = ThreadingHTTPServer((a.host, a.port), make_handler(runs))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    shown = f"for {state.name}" if state else f"for {len(runs.scan())} run(s) under {len(a.runs_root)} root(s)"
    print(f"dashboard {shown} on http://{a.host}:{a.port}/", flush=True)
    opened, ended_at = time.time(), None
    try:
        while True:
            time.sleep(5)
            if a.exit_after is not None and time.time() - opened >= a.exit_after:
                print("the time given with --exit-after has passed; dashboard stopping", flush=True)
                break
            if a.exit_after_run_end is None:
                continue
            ended_at = (ended_at or time.time()) if run_is_over(read_jsonl(state.run / "stages.jsonl"), state.run) else None
            # The end mark of an earlier run is ignored for the first minute, until this run has written its start.
            if ended_at and time.time() - ended_at >= a.exit_after_run_end and time.time() - opened > 60:
                print("the run has ended; dashboard stopping", flush=True)
                break
    except KeyboardInterrupt:
        pass
    server.shutdown()


if __name__ == "__main__":
    main()
