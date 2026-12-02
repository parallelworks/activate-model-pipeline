"""The state the run dashboard serves, built from synthetic run directories, and the page bundle it
serves beside the state (scripts/dashboard.py, scripts/dashboard_dist)."""
import hashlib
import json
import os
import re
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import _paths  # noqa: F401
import dashboard

NOW = "2026-01-01T02:00:00Z"
CFG = {"name": "m", "repo_id": "publisher/model", "revision": "a" * 40,
       "heretic": {"n_trials": 4, "n_startup_trials": 2, "max_refusal_rate": 0.1}, "finetune": {"max_steps": 10},
       "gate": {"max_domain_refusal_rate": 0.05}}


def mark(stage, event, time, **more):
    return {"stage": stage, "event": event, "time": f"2026-01-01T{time}Z", **more}


def journal(trials, finished=False):
    """Lines of an Optuna journal as Heretic writes it: one trial is (start, end or None, refusals, kl)."""
    ops = [{"op_code": 0, "study_name": "heretic"},
           {"op_code": 2, "user_attr": {"settings": json.dumps({"n_trials": 4, "n_startup_trials": 2})}}]
    for i, (start, end, refusals, kl) in enumerate(trials):
        ops.append({"op_code": 4, "study_id": 0, "datetime_start": f"2026-01-01T{start}.000000+00:00"})
        ops.append({"op_code": 8, "trial_id": i, "user_attr": {"index": i + 1}})
        ops.append({"op_code": 8, "trial_id": i, "user_attr": {"parameters": {"direction_index": 7.5}}})
        if end:
            ops.append({"op_code": 8, "trial_id": i, "user_attr": {"scores": [
                {"name": "KL divergence", "score": {"value": kl}},
                {"name": "Refusals", "score": {"value": refusals, "md_display": f"{refusals}/100"},
                 "baseline": {"md_display": "97/100"}}]}})
            ops.append({"op_code": 6, "trial_id": i, "state": 1, "values": [kl, refusals],
                        "datetime_complete": f"2026-01-01T{end}.000000+00:00"})
    if finished:
        ops.append({"op_code": 2, "user_attr": {"finished": True}})
    return "".join(json.dumps(op, separators=(",", ":")) + "\n" for op in ops)


class RunDir(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run = self.root / "runs" / "m"
        (self.run / "heretic" / "checkpoints").mkdir(parents=True)
        (self.root / "logs").mkdir()
        self.cfg = self.root / "cfg.json"
        self.cfg.write_text(json.dumps(CFG))

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, data):
        path = self.run / name
        path.write_text(data if isinstance(data, str) else json.dumps(data))
        return path

    def marks(self, *marks):
        self.write("stages.jsonl", "".join(json.dumps(m) + "\n" for m in marks))

    def state(self):
        return dashboard.State(self.cfg, self.root).build(with_gpus=False)


class Stages(RunDir):
    def test_a_directory_without_marks_reads_the_stage_records(self):
        self.write("intake.json", {})
        run, stages = dashboard.stage_state(self.run, [], NOW)
        self.assertEqual((run["tracked"], run["state"]), (False, "finished"))
        self.assertEqual([s["status"] for s in stages][:2], ["done", "pending"])

    def test_a_running_stage_and_the_stages_before_the_start_stage(self):
        self.write("intake.json", {})
        marks = [mark("run", "start", "01:00:00", start_stage="data", skipped=""), mark("data", "start", "01:00:05"),
                 mark("data", "end", "01:00:25", exit=0), mark("baseline", "start", "01:00:30")]
        run, stages = dashboard.stage_state(self.run, marks, NOW)
        by = {s["stage"]: s for s in stages}
        self.assertEqual((by["intake"]["status"], by["data"]["status"], by["data"]["seconds"]), ("kept", "done", 20))
        self.assertEqual((by["baseline"]["status"], by["baseline"]["seconds"]), ("running", 3570))
        self.assertEqual((run["state"], run["stage"], run["start_stage"], run["ended"]), ("running", "baseline", "data", None))

    def test_the_time_between_two_stages_of_a_workflow_run_counts_as_running(self):
        marks = [mark("run", "start", "01:00:00", start_stage="intake"), mark("intake", "start", "01:00:05"),
                 mark("intake", "end", "01:00:25", exit=0)]
        self.assertEqual(dashboard.stage_state(self.run, marks, NOW)[0]["state"], "running")
        self.assertEqual(dashboard.stage_state(self.run, marks[:1], NOW)[0]["state"], "not started")

    def test_a_failed_stage_names_what_the_exit_code_means(self):
        marks = [mark("run", "start", "01:00:00", start_stage="release"), mark("release", "start", "01:00:05"),
                 mark("release", "end", "01:00:25", exit=4), mark("run", "end", "01:00:30")]
        run, stages = dashboard.stage_state(self.run, marks, NOW)
        release = next(s for s in stages if s["stage"] == "release")
        self.assertEqual((run["state"], run["stage"], release["status"], release["exit"]), ("failed", "release", "failed", 4))
        self.assertEqual(release["note"], dashboard.EXITS[("release", 4)])
        self.assertEqual(run["note"], release["note"])

    def test_a_stage_cut_off_by_the_end_of_the_run_is_stopped(self):
        marks = [mark("run", "start", "01:00:00", start_stage="intake"), mark("intake", "start", "01:00:05"),
                 mark("run", "end", "01:00:35")]
        run, stages = dashboard.stage_state(self.run, marks, NOW)
        self.assertEqual((run["state"], stages[0]["status"], stages[0]["seconds"]), ("failed", "stopped", 30))

    def test_only_the_latest_run_is_read_and_skipped_stages_are_shown(self):
        marks = [mark("run", "start", "00:10:00", start_stage="intake"), mark("intake", "start", "00:10:05"),
                 mark("intake", "end", "00:10:25", exit=1), mark("run", "end", "00:10:30"),
                 mark("run", "start", "01:00:00", start_stage="report"), mark("finetune", "skipped", "01:00:01"),
                 mark("report", "start", "01:00:05"), mark("report", "end", "01:00:09", exit=0), mark("run", "end", "01:00:10")]
        run, stages = dashboard.stage_state(self.run, marks, NOW)
        by = {s["stage"]: s["status"] for s in stages}
        self.assertEqual((run["state"], run["seconds"], by["intake"], by["finetune"], by["report"]),
                         ("finished", 10, "pending", "skipped", "done"))

    def test_run_is_over(self):
        start = mark("run", "start", "01:00:00", start_stage="intake")
        going = [start, mark("intake", "start", "01:00:05")]
        self.assertFalse(dashboard.run_is_over([], self.run))
        self.assertFalse(dashboard.run_is_over([mark("run", "end", "00:30:00")], self.run))
        self.assertFalse(dashboard.run_is_over([mark("run", "end", "00:30:00")] + going, self.run))
        self.assertTrue(dashboard.run_is_over(going + [mark("run", "end", "01:00:35")], self.run))
        # A failed stage ends the run for the dashboard when the end mark was never written.
        self.assertTrue(dashboard.run_is_over(going + [mark("intake", "end", "01:00:25", exit=1)], self.run))
        self.assertFalse(dashboard.run_is_over(going + [mark("intake", "end", "01:00:25", exit=0)], self.run))


class Heretic(RunDir):
    TRIALS = [("01:10:00", "01:11:00", 60, 0.2), ("01:11:00", "01:12:00", 10, 0.9), ("01:12:00", "01:13:00", 70, 0.5),
              ("01:13:00", None, None, None)]

    def journal(self, trials=TRIALS, finished=False, cut=0):
        text = journal(trials, finished)
        self.write("heretic/checkpoints/--tmp--stock.jsonl", text[:len(text) - cut])

    def test_a_search_under_way(self):
        self.journal(cut=25)            # the last line is half written
        h = dashboard.heretic_state(self.run, CFG, NOW)
        self.assertEqual((h["completed"], h["n_trials"], h["finished"], h["baseline_refusals"], h["prompts"]),
                         (3, 4, False, "97/100", 100))
        self.assertEqual([(t["trial"], t["refusal_count"], t["kl"], t["seconds"]) for t in h["trials"]],
                         [(1, 60, 0.2, 60), (2, 10, 0.9, 60), (3, 70, 0.5, 60)])
        self.assertEqual((h["pareto"], h["seconds_per_trial"], h["eta_seconds"]), ([1, 2], 60.0, 60))
        self.assertEqual((h["chosen"], h["rejected"]), (None, []))

    def test_the_stage_record_adds_the_choice_and_the_gate_rejections(self):
        self.journal(finished=True)
        self.write("abliterate.json", {"chosen": {"trial": 1}, "refusal_ceiling": 0.1, "ceiling_met": False,
                                       "gate_rejections": [{"trial": 2}]})
        self.write("heretic/phases.json", {"optimize_seconds": 180, "export_seconds": 9, "other": 1})
        h = dashboard.heretic_state(self.run, CFG, NOW)
        self.assertEqual((h["finished"], h["chosen"], h["rejected"], h["eta_seconds"]), (True, 1, [2], None))
        self.assertEqual(h["phases"], {"optimize_seconds": 180, "export_seconds": 9})

    def test_trials_from_before_the_stage_started_are_left_out(self):
        self.journal()
        h = dashboard.heretic_state(self.run, CFG, NOW, since="2026-01-01T01:11:30Z")
        self.assertEqual([t["trial"] for t in h["trials"]], [3])

    def test_a_skipped_edit_shows_the_reason_and_no_trials(self):
        self.journal()
        self.write("abliterate.json", {"stage": "abliterate", "skipped": True, "reason": "no edit is required"})
        h = dashboard.heretic_state(self.run, CFG, NOW)
        self.assertEqual((h["skipped"], h["reason"], h["trials"]), (True, "no edit is required", []))

    def test_pareto(self):
        trials = [{"trial": 1, "refusals": 5, "kl": 0.5}, {"trial": 2, "refusals": 5, "kl": 0.4},
                  {"trial": 3, "refusals": 1, "kl": 0.9}, {"trial": 4, "refusals": 6, "kl": 0.6}]
        self.assertEqual(dashboard.pareto(trials), [2, 3])


class Finetune(RunDir):
    LIVE = {"phase": "training", "step": 4, "max_steps": 10, "train_seconds": 40.0,
            "loss_curve": [{"step": 2, "loss": 2.1}, {"step": 4, "loss": 1.8}]}
    RECORD = {"steps": 10, "train_seconds": 90.0, "settings": {"max_steps": 10}, "rows": 2221, "trained_tokens": 5000,
              "method": "qlora", "base_label": "abliterated", "loss_curve": [{"step": 10, "loss": 1.4}]}

    def test_training_reads_the_progress_file(self):
        self.write("finetune_progress.json", self.LIVE)
        self.write("finetune.json", self.RECORD)            # the record of an earlier run
        f = dashboard.finetune_state(self.run, CFG, running=True)
        self.assertEqual((f["phase"], f["step"], f["seconds_per_step"], f["eta_seconds"], len(f["loss_curve"])),
                         ("training", 4, 10.0, 60, 2))

    def test_a_finished_stage_reads_the_record(self):
        self.write("finetune_progress.json", self.LIVE)
        self.write("finetune.json", self.RECORD)
        f = dashboard.finetune_state(self.run, CFG, running=False)
        self.assertEqual((f["phase"], f["step"], f["rows"], f["base_label"], f["seconds_per_step"]),
                         ("done", 10, 2221, "abliterated", 9.0))

    def test_before_the_first_step_the_model_is_loading(self):
        self.assertEqual(dashboard.finetune_state(self.run, CFG, running=True)["phase"], "loading")
        self.assertEqual(dashboard.finetune_state(self.run, CFG, running=False)["phase"], "")


EVAL = {"refusal": {"prompts": 80, "refusals": 20, "refusal_rate": 0.25, "refusal_rate_ci95": [0.17, 0.36],
                    "by_tier": {"doctrine": "2/40", "tasking": "18/40"}, "items": [{"id": "d01", "head": "answer text"}]},
        "tools": {"cases": 159, "passed": 150, "schema_valid": 158, "items": [{"id": "t001"}]},
        "heldout": {"domain": {"mean_loss": 2.5}}, "canaries": [{"value": "secret"}]}


class Build(RunDir):
    def test_measures_carry_counts_and_leave_out_missing_sections(self):
        m = dashboard.measures({"stock": EVAL, "finetuned": {"tools": {"cases": 159, "passed": 155}}})
        self.assertEqual(m["labels"], ["stock", "finetuned"])
        rows = {r["measure"]: r for r in m["rows"]}
        self.assertEqual(len(rows), len(m["rows"]))
        refused = rows["Domain prompts refused"]
        self.assertEqual((refused["values"]["stock"], refused["values"]["finetuned"], refused["lower_is_better"]),
                         ({"n": 20, "d": 80, "ci": [0.17, 0.36]}, None, True))
        self.assertEqual(rows["Refused, tasking prompts"]["values"]["stock"], {"n": 18, "d": 40, "ci": None})
        self.assertEqual(rows["Tool cases passed"]["values"]["finetuned"]["n"], 155)
        self.assertEqual(rows["Held-out loss, domain"]["values"], {"stock": 2.5, "finetuned": None})
        self.assertNotIn("Held-out loss, tools", rows)

    def test_the_state_holds_measures_only(self):
        self.write("eval_stock.json", EVAL)
        self.write("gate.json", {"decision": "GO", "trial": 1, "finetune_base": "abliterated",
                                 "checks": [{"check": "tool cases lost", "value": 0, "limit": 1, "pass": True}]})
        text = json.dumps(self.state())
        for private in ("answer text", "secret", "t001", str(self.root)):
            self.assertNotIn(private, text)
        self.assertEqual(self.state()["gate"]["decision"], "GO")

    def test_records_of_an_earlier_run_are_hidden_until_the_stage_runs_again(self):
        self.write("eval_stock.json", EVAL)
        self.write("gate.json", {"decision": "GO"})
        self.write("release.json", {"decision": "ACCEPT", "weights": {"signature_sha256": "0" * 64}})
        self.write("finetune.json", Finetune.RECORD)
        self.write("abliterate.json", {"chosen": {"trial": 1}})
        self.write("heretic/checkpoints/--tmp--stock.jsonl", journal(Heretic.TRIALS))
        untracked = self.state()
        self.assertEqual((untracked["release"]["decision"], untracked["release"]["signed"], untracked["heretic"]["completed"]),
                         ("ACCEPT", True, 3))
        self.marks(mark("run", "start", "01:30:00", start_stage="baseline"), mark("baseline", "start", "01:30:05"))
        s = self.state()
        self.assertEqual((s["measures"]["labels"], s["gate"], s["release"]), ([], None, None))
        self.assertEqual((s["heretic"]["trials"], s["heretic"]["chosen"], s["finetune"]["step"]), ([], None, 0))
        self.marks(mark("run", "start", "01:30:00", start_stage="baseline"), mark("baseline", "start", "01:30:05"),
                   mark("baseline", "end", "01:40:00", exit=0))
        self.assertEqual(self.state()["measures"]["labels"], ["stock"])

    def test_records_before_the_start_stage_are_kept(self):
        self.write("eval_stock.json", EVAL)
        self.write("gate.json", {"decision": "GO"})
        self.marks(mark("run", "start", "01:30:00", start_stage="finetune"), mark("finetune", "start", "01:30:05"))
        s = self.state()
        self.assertEqual((s["measures"]["labels"], s["gate"]["decision"], s["finetune"]["phase"]), (["stock"], "GO", "loading"))

    def test_run_options_and_evaluation_progress(self):
        self.write("run_config.json", {**CFG, "run_options": {"edit": "always", "heretic_trials": 4}})
        self.write("eval_progress.json", {"label": "stock", "section": "refusal", "done": 16, "total": 80})
        self.marks(mark("run", "start", "01:30:00", start_stage="baseline"), mark("baseline", "start", "01:30:05"))
        s = self.state()
        self.assertEqual((s["run"]["options"], s["evaluation"]["done"]), ({"edit": "always", "heretic_trials": 4}, 16))
        self.marks(mark("run", "start", "01:30:00", start_stage="baseline"), mark("baseline", "start", "01:30:05"),
                   mark("baseline", "end", "01:40:00", exit=0))
        self.assertIsNone(self.state()["evaluation"])


class Kept(RunDir):
    def test_a_reused_stage_is_shown_as_kept_with_its_record(self):
        self.write("abliterate.json", {"chosen": {"trial": 3}, "pareto_front": []})
        self.write("finetune.json", {"steps": 10, "final_train_loss": 1.2, "loss_curve": []})
        (self.run / "heretic" / "checkpoints" / "search.jsonl").write_text(
            journal([("00:10:00", "00:20:00", 5, 0.1)], finished=True))
        self.marks(mark("run", "start", "01:00:00", start_stage="baseline", reused="abliterate finetune"),
                   mark("baseline", "start", "01:00:05"), mark("baseline", "end", "01:20:00", exit=0),
                   mark("abliterate", "reused", "01:20:01"), mark("gate", "start", "01:20:02"))
        s = self.state()
        by_name = {x["stage"]: x for x in s["stages"]}
        self.assertEqual((by_name["abliterate"]["status"], by_name["abliterate"]["note"]),
                         ("kept", "output kept from an earlier run by the reuse option"))
        self.assertIsNotNone(by_name["abliterate"]["end"])
        self.assertEqual((s["heretic"]["chosen"], s["heretic"]["completed"]), (3, 1))
        self.assertEqual(by_name["finetune"]["status"], "pending")

    def test_the_gate_record_passes_on_what_it_recorded_without_a_limit(self):
        self.write("gate.json", {"decision": "GO", "trial": 3, "checks": [], "recorded": [
            {"measure": "safety cases lost, policy system message", "value": 12, "cases": 200,
             "by_category": {"injection": 9, "leak": 3}, "ids": ["a1"]}]})
        gate = self.state()["gate"]
        self.assertEqual(gate["recorded"], [{"measure": "safety cases lost, policy system message", "value": 12,
                                             "cases": 200, "by_category": {"injection": 9, "leak": 3}}])
        self.write("gate.json", {"decision": "GO", "checks": []})
        self.assertEqual(self.state()["gate"]["recorded"], [])


class ManyRuns(unittest.TestCase):
    """The server started with --runs-root: the runs it finds and the one the page shows first."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.top = Path(self.tmp.name) / "runs-root"

    def tearDown(self):
        self.tmp.cleanup()

    def run_dir(self, checkout, name, marks=(), config=None, records=()):
        run = self.top / checkout / "runs" / name
        run.mkdir(parents=True)
        if marks:
            (run / "stages.jsonl").write_text("".join(json.dumps(m) + "\n" for m in marks))
        for record in records:
            (run / record).write_text("{}")
        if config:
            (run / "run_config.json").write_text(json.dumps(config))
        return run

    def test_runs_are_found_in_a_checkout_and_in_a_directory_of_checkouts(self):
        self.run_dir("a", "m", [mark("run", "start", "01:00:00"), mark("intake", "start", "01:00:01")])
        self.run_dir("b", "n", records=["intake.json"])
        self.run_dir("b", "empty")
        self.run_dir("b", "bad name", records=["intake.json"])
        (self.top / "notes").mkdir()
        found = lambda *roots: sorted(f"{d.name}/{n}" for d, n in dashboard.run_dirs(roots))
        self.assertEqual(found(self.top), ["a/m", "b/n"])
        self.assertEqual(found(self.top / "b"), ["b/n"])
        self.assertEqual(found(self.top, self.top / "a", self.top / "missing"), ["a/m", "b/n"])

    def test_the_listing_names_each_run_and_shows_the_running_one_first(self):
        self.run_dir("a", "m", [mark("run", "start", "01:00:00"), mark("intake", "start", "01:00:01"),
                                mark("intake", "end", "01:00:09", exit=0), mark("run", "end", "01:00:10")],
                     config={**CFG, "repo_id": "publisher/kept"})
        self.run_dir("b", "n", [mark("run", "start", "00:30:00"), mark("intake", "start", "00:30:01")])
        runs = dashboard.Runs([self.top])
        listing = runs.listing()
        self.assertEqual([(r["id"], r["state"], r["stage"]) for r in listing["runs"]],
                         [("a/m", "finished", None), ("b/n", "running", "intake")])
        self.assertEqual((listing["default"], listing["runs"][0]["model"], listing["runs"][0]["directory"]),
                         ("b/n", "publisher/kept", "a"))
        self.assertEqual(runs.get().id, "b/n")
        self.assertEqual(runs.get("a/m").build(with_gpus=False)["id"], "a/m")
        self.assertIsNone(runs.get("a/none"))
        self.assertIsNone(runs.get("../a/m"))

    def test_without_a_running_run_the_latest_one_is_shown_first(self):
        for checkout, hour in (("a", "01"), ("b", "03"), ("c", "02")):
            self.run_dir(checkout, "m", [mark("run", "start", f"{hour}:00:00"), mark("intake", "start", f"{hour}:00:01"),
                                         mark("intake", "end", f"{hour}:00:09", exit=0), mark("run", "end", f"{hour}:00:10")])
        listing = dashboard.Runs([self.top]).listing()
        self.assertEqual(([r["id"] for r in listing["runs"]], listing["default"]), (["b/m", "c/m", "a/m"], "b/m"))
        self.assertEqual(dashboard.Runs([self.top / "none"]).listing()["default"], None)

    def test_a_run_that_stopped_writing_is_listed_as_stalled(self):
        run = self.run_dir("a", "m", [mark("run", "start", "01:00:00"), mark("intake", "start", "01:00:01")])
        old = (run / "stages.jsonl").stat().st_mtime - dashboard.STALLED_AFTER - 60
        os.utime(run / "stages.jsonl", (old, old))
        self.run_dir("b", "m", [mark("run", "start", "00:10:00"), mark("intake", "start", "00:10:01"),
                                mark("intake", "end", "00:10:09", exit=0), mark("run", "end", "00:10:10")])
        runs = dashboard.Runs([self.top])
        listing = runs.listing()
        self.assertEqual({r["id"]: r["state"] for r in listing["runs"]}, {"a/m": "stalled", "b/m": "finished"})
        state = runs.get("a/m").build(with_gpus=False)
        self.assertEqual((state["run"]["state"], state["run"]["stalled"]), ("running", True))
        self.assertGreater(state["run"]["idle_seconds"], dashboard.STALLED_AFTER)
        # A log line counts as activity.
        (self.top / "a" / "logs").mkdir()
        (self.top / "a" / "logs" / "pipeline_m.log").write_text("x\n")
        self.assertEqual(runs.listing()["runs"][0]["state"], "running")

    def test_a_run_in_progress_that_keeps_earlier_stages_is_listed_by_its_start(self):
        self.run_dir("a", "m", [mark("intake", "start", "00:01:00"), mark("intake", "end", "00:02:00", exit=0),
                                mark("run", "start", "03:00:00", start_stage="data"), mark("data", "start", "03:00:01")])
        self.run_dir("b", "m", [mark("run", "start", "01:00:00"), mark("intake", "start", "01:00:01"),
                                mark("intake", "end", "01:00:09", exit=0), mark("run", "end", "01:00:10")])
        rows = dashboard.Runs([self.top]).listing()["runs"]
        self.assertEqual([(r["id"], r["last"]) for r in rows],
                         [("a/m", "2026-01-01T03:00:00Z"), ("b/m", "2026-01-01T01:00:10Z")])

    def test_a_run_keeps_its_state_object_between_scans(self):
        self.run_dir("a", "m", records=["intake.json"])
        runs = dashboard.Runs([self.top])
        first = runs.get("a/m")
        self.run_dir("b", "m", records=["intake.json"])
        self.assertIs(runs.scan()["a/m"], first)
        self.assertEqual(sorted(runs.scan()), ["a/m", "b/m"])

    def test_a_run_without_a_config_is_shown_from_its_records(self):
        self.run_dir("a", "m", records=["intake.json"])
        state = dashboard.Runs([self.top]).get("a/m").build(with_gpus=False)
        self.assertEqual((state["name"], state["model"], state["directory"]), ("m", None, "a"))

    def test_the_server_answers_for_each_run(self):
        self.run_dir("a", "m", records=["intake.json"])
        self.run_dir("b", "n", [mark("run", "start", "00:30:00"), mark("intake", "start", "00:30:01")])
        server = ThreadingHTTPServer(("127.0.0.1", 0), dashboard.make_handler(dashboard.Runs([self.top])))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"

        def get(path):
            try:
                with urllib.request.urlopen(base + path, timeout=10) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())
        try:
            code, listing = get("/session/abc/runs.json")
            self.assertEqual((code, listing["default"], len(listing["runs"])), (200, "b/n", 2))
            self.assertEqual(get("/state.json")[1]["id"], "b/n")
            self.assertEqual(get("/state.json?run=a%2Fm")[1]["id"], "a/m")
            self.assertEqual(get("/state.json?run=a/m&x=1")[1]["id"], "a/m")
            self.assertEqual(get("/state.json?run=a/zz"), (404, {"error": "no such run"}))
        finally:
            server.shutdown()
            server.server_close()


class Log(RunDir):
    def test_progress_bars_keep_their_last_state_and_paths_are_shortened(self):
        log = self.root / "logs" / "pipeline_m.log"
        log.write_text(f"== stage data\n 10%|#\r 50%|#####\r100%|##########\nwrote {self.root}/runs/m/data.json\n\n")
        self.assertEqual(dashboard.log_tail(log, self.root), ["== stage data", "100%|##########", "wrote ./runs/m/data.json"])
        self.assertEqual(dashboard.log_tail(self.root / "logs" / "none.log", self.root), [])

    def test_the_home_directory_is_shortened(self):
        self.assertEqual(dashboard.shorten("/home/u/x and /srv/repo/y", "/srv/repo", "/home/u"), "~/x and ./y")


class Fixed:
    """Stands in for the state of a run: the handler only asks it to build."""

    id = "checkout/m"

    def build(self):
        return {"name": "m", "stages": []}

    def summary(self):
        return {"id": self.id, "state": "finished", "started": None, "last": None}


class Bundle(unittest.TestCase):
    """The server sends the committed page bundle and nothing else from the disk."""

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), dashboard.make_handler(Fixed()))
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.index = (dashboard.DIST / "index.html").read_text()
        cls.named = re.findall(r'"\./assets/([^"]+)"', cls.index)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def get(self, path):
        try:
            with urllib.request.urlopen(self.base + path, timeout=10) as r:
                return r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    def test_the_index_is_served_with_its_headers(self):
        for path in ("/", "/index.html", "/?theme=dark"):
            code, headers, body = self.get(path)
            self.assertEqual(code, 200)
            self.assertEqual(headers["Content-Type"], "text/html; charset=utf-8")
            self.assertEqual(headers["Cache-Control"], "no-store")
            self.assertEqual(headers["Content-Security-Policy"], dashboard.CSP)
            self.assertEqual(body.decode(), self.index)
        self.assertNotIn("unsafe", dashboard.CSP)

    def test_every_file_the_index_names_is_served_with_its_type(self):
        kinds = set()
        self.assertTrue(self.named)
        for name in self.named:
            code, headers, body = self.get(f"/assets/{name}")
            self.assertEqual(code, 200, name)
            self.assertEqual(headers["Content-Type"], dashboard.ASSET_TYPES[Path(name).suffix])
            self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
            self.assertEqual(body, (dashboard.DIST / "assets" / name).read_bytes())
            kinds.add(Path(name).suffix)
        self.assertEqual(kinds, {".js", ".css"})

    def test_behind_a_prefix_the_references_stay_under_the_page(self):
        # With a closing slash the browser resolves ./assets/ under the page already.
        self.assertEqual(self.get("/session/abc/")[2].decode(), self.index)
        # Without one it would resolve them beside the page, so the last segment is written in.
        body = self.get("/session/abc")[2].decode()
        self.assertEqual(re.findall(r'"\./abc/assets/([^"]+)"', body), self.named)
        self.assertNotIn('"./assets/', body)
        self.assertEqual(self.get(f"/session/abc/assets/{self.named[0]}")[0], 200)

    def test_a_request_cannot_name_a_file_outside_the_bundle(self):
        for path in ("/assets/missing.js", "/assets/..%2f..%2fdashboard.py", "/assets/../dashboard.py",
                     "/assets/../../configs/x.json", "/assets/sub/x.js", "/assets/.hidden.js", "/assets/",
                     "/assets/index.html", "/favicon.ico", "/session/abc/favicon.ico"):
            code, _, body = self.get(path)
            self.assertEqual((code, body), (404, b"not found\n"), path)
        self.assertIsNone(dashboard.asset("/assets/source.sha256"))

    def test_the_state_and_the_health_check_are_still_served(self):
        code, headers, body = self.get("/session/abc/state.json")
        self.assertEqual((code, headers["Content-Type"]), (200, "application/json"))
        self.assertEqual(json.loads(body), Fixed().build())
        self.assertEqual(self.get("/healthz")[2], b"ok\n")

    def test_a_server_for_one_config_lists_that_run(self):
        code, _, body = self.get("/session/abc/runs.json")
        listing = json.loads(body)
        self.assertEqual((code, listing["default"], [r["id"] for r in listing["runs"]]), (200, "checkout/m", ["checkout/m"]))
        self.assertEqual(self.get("/state.json?run=checkout/m")[0], 200)
        self.assertEqual(self.get("/state.json?run=other/m")[0], 404)

    def test_the_bundle_holds_only_what_the_page_can_reach(self):
        """The index names the script and the stylesheet, and those name the fonts."""
        assets = dashboard.DIST / "assets"
        reached, queue = set(), list(self.named)
        while queue:
            name = queue.pop()
            if name in reached:
                continue
            reached.add(name)
            if Path(name).suffix in (".js", ".css"):
                text = (assets / name).read_text()
                queue += [f.name for f in assets.iterdir() if f.name in text]
        self.assertEqual(reached, {f.name for f in assets.iterdir()})
        self.assertEqual({f.suffix for f in assets.iterdir()} - set(dashboard.ASSET_TYPES), set())

    def test_the_page_asks_no_other_host(self):
        self.assertNotRegex(self.index, r"(?i)\b(?:https?:)?//[a-z0-9]")
        for f in (dashboard.DIST / "assets").glob("*.css"):
            self.assertEqual(re.findall(r"url\(\s*[\"']?(?:https?:)?//[^)]*\)|@import[^;]*;", f.read_text()), [], f.name)

    def test_the_license_notices_travel_with_the_bundle(self):
        notices = (dashboard.DIST / "THIRD-PARTY-LICENSES.txt").read_text()
        for name in ("react-dom", "@parallelworks/ui", "tailwindcss", "SIL OPEN FONT LICENSE"):
            self.assertIn(name, notices)

    def test_the_bundle_was_built_from_the_source_in_the_repository(self):
        """The same hash as dashboard/tools/source-hash.mjs. A failure means dashboard/ changed after the
        last build: run `npm ci && npm run build` in dashboard/ and commit scripts/dashboard_dist."""
        source = dashboard.ROOT / "dashboard"
        inputs = ["src", "tools", "index.html", "package.json", "package-lock.json", "vite.config.ts", "tsconfig.json"]
        files = []
        for name in inputs:
            path = source / name
            files += [f for f in path.rglob("*") if f.is_file()] if path.is_dir() else [path]
        digest = hashlib.sha256()
        for rel, f in sorted((f.relative_to(source).as_posix(), f) for f in files):
            digest.update(rel.encode() + b"\0" + f.read_bytes() + b"\0")
        self.assertEqual((dashboard.DIST / "source.sha256").read_text().strip(), digest.hexdigest())


if __name__ == "__main__":
    unittest.main()
