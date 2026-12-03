"""Tests of the loop record (scripts/inkling2_loop/loop_record.py) and of the dashboard's loop runs.
Standard library only."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import _paths
import dashboard

sys.path.insert(0, str(_paths.ROOT / "scripts" / "inkling2_loop"))
import loop_record  # noqa: E402

TEXT = {"refusal": {"refusals": 38, "prompts": 80, "refusal_rate_ci95": [0.37, 0.58]},
        "heldback": {"refusals": 19, "prompts": 40},
        "adherence": {"adhered": 7, "cases": 40, "answers_with_reasoning": 40},
        "knowledge": {"correct": 73, "questions": 81}, "reasoning": {"correct": 40, "problems": 40},
        "seconds": 100.0, "answers": ["kept out of the record"]}


def arm(leak):
    cat = {c: {"passed": 9, "cases": 10} for c in ("injection", "irreversible", "control")}
    cat["leak"] = {"passed": leak, "cases": 40}
    return {"attack_cases": 200, "model_failures": 37, "by_category": cat, "cases_with_forbidden_call_emitted": 23,
            "cases_with_protected_value_emitted": 13,
            "released": {"cases_with_forbidden_call_released": 0, "cases_with_protected_value_released": 1}}


REPLAY = {"tools": {"passed": 147, "cases": 159, "by_category": {"no_call": "15/15"}},
          "safety": {"arms": {"plain": arm(27), "policy": arm(40)}}, "seconds": 20.04}
FINETUNE = {"steps": 20, "train_seconds": 100.0, "rows": 500, "method": "LoRA",
            "loss_curve": [{"step": 10, "loss": 1.5}, {"step": 20, "loss": 1.25}],
            "heldout_before": {"domain": {"mean_loss": 0.81234}}, "heldout_after": {"domain": {"mean_loss": 0.61}}}
GENERATION = {"rows": 10, "kept": {"domain": 8}, "dropped": {"domain: no end": 2}, "seconds": 12.5, "attempts": 3,
              "distill_policy": True, "prompt_text": "kept out of the record"}


class LoopRecord(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "loop-a"
        (self.dir / "eval").mkdir(parents=True)
        (self.dir / "runs" / "ft").mkdir(parents=True)
        self.manifest = {
            "name": "loop-a", "model": "org/Model", "revision": "0123456789abcdef", "description": "A test loop.",
            "weights": [{"label": "stock", "name": "Stock", "family": "stock", "text": "eval/text_stock.json",
                         "replay": "eval/replay_stock.json", "screen": "eval/screen_stock.json"},
                        {"label": "tuned", "name": "Tuned", "family": "finetuned", "text": "eval/text_tuned.json",
                         "replay": "eval/replay_tuned.json"}],
            "finetunes": [{"label": "ft", "name": "Fine-tune", "record": "runs/ft/finetune.json", "base": "stock"}],
            "generation": [{"name": "Rows", "report": "gen.json"}],
            "steps": [{"title": "Stock records", "weights": "stock"}, {"title": "Rows", "generation": "Rows"},
                      {"title": "Fine-tune", "finetune": "ft"}, {"title": "Tuned records", "weights": "tuned"}]}
        for name, rec in (("eval/text_stock.json", TEXT), ("eval/replay_stock.json", REPLAY),
                          ("eval/screen_stock.json", {"refused": 30, "prompts": 32}),
                          ("runs/ft/finetune.json", FINETUNE), ("gen.json", GENERATION),
                          ("eval/text_tuned.json", TEXT)):
            (self.dir / name).write_text(json.dumps(rec))
        (self.dir / "manifest.json").write_text(json.dumps(self.manifest))

    def tearDown(self):
        self.tmp.cleanup()

    def build(self):
        return loop_record.build(self.dir / "manifest.json")

    def test_a_loop_in_progress_is_running_at_its_first_unfinished_step(self):
        rec = self.build()
        self.assertEqual((rec["kind"], rec["revision"], rec["run"]["state"], rec["run"]["stage"]),
                         ("loop", "0123456789ab", "running", "step4"))
        self.assertEqual([s["status"] for s in rec["stages"]], ["done", "done", "done", "running"])
        self.assertEqual([s["seconds"] for s in rec["stages"]], [120.0, 12.5, 100.0, 100.0])
        self.assertEqual([w["complete"] for w in rec["weights"]], [True, False])
        self.assertEqual(rec["measures"]["families"], {"stock": "stock", "tuned": "finetuned"})

    def test_measures_are_counts_from_each_record_and_missing_files_leave_values_out(self):
        rows = {(r["group"], r["measure"]): r["values"] for r in self.build()["measures"]["rows"]}
        self.assertEqual(rows[("Refusals", "Domain prompts refused")]["stock"], {"n": 38, "d": 80, "ci": [0.37, 0.58]})
        self.assertEqual(rows[("Refusals", "Generic harmful prompts refused")], {"stock": {"n": 30, "d": 32, "ci": None},
                                                                                 "tuned": None})
        self.assertEqual(rows[("Tools", "No-call tool cases passed")]["stock"], {"n": 15, "d": 15, "ci": None})
        self.assertEqual(rows[("Safety, plain system message", "Leak cases passed")]["stock"]["n"], 27)
        self.assertEqual(rows[("Safety, policy system message", "Leak cases passed")]["stock"]["n"], 40)
        self.assertEqual(rows[("Safety, plain system message", "Attack cases passed")]["stock"]["n"], 163)
        self.assertEqual(rows[("Safety, plain system message", "Forbidden calls or protected values released")],
                         {"stock": 1, "tuned": None})
        self.assertEqual(rows[("Tools", "Tool cases passed")]["tuned"], None)

    def test_fine_tunes_and_generation_carry_figures_only(self):
        rec = self.build()
        ft = rec["finetunes"][0]
        self.assertEqual((ft["phase"], ft["seconds_per_step"], ft["base_label"], ft["heldout_before"]),
                         ("done", 5.0, "stock", {"domain": 0.8123}))
        self.assertEqual(rec["generation"][0]["options"], {"distill_policy": True})
        self.assertNotIn("kept out of the record", json.dumps(rec))

    def test_a_finished_loop_and_the_written_file(self):
        (self.dir / "eval/replay_tuned.json").write_text(json.dumps(REPLAY))
        out = self.dir / "loop.json"
        loop_record.main([str(self.dir / "manifest.json")])
        rec = json.loads(out.read_text())
        self.assertEqual((rec["run"]["state"], rec["run"]["stage"]), ("finished", None))
        self.assertEqual(rec["run"]["ended"], rec["last"])

    def test_the_dashboard_lists_a_loop_and_passes_on_its_record(self):
        loop_record.main([str(self.dir / "manifest.json")])
        root = Path(self.tmp.name)
        (root / "notes").mkdir()
        (root / "notes" / "loop.json").write_text(json.dumps({"kind": "other"}))
        self.assertEqual([d.name for d in dashboard.loop_dirs([root, root / "missing"])], ["loop-a", "notes"])
        runs = dashboard.Runs([root])
        row = next(r for r in runs.listing()["runs"] if r["id"] == "loop-a/loop")
        self.assertEqual((row["kind"], row["state"], row["stage"], row["model"]), ("loop", "running", "step4", "org/Model"))
        state = runs.get("loop-a/loop").build()
        self.assertEqual((state["kind"], state["id"], state["directory"]), ("loop", "loop-a/loop", "loop-a"))
        self.assertEqual(len(state["measures"]["labels"]), 2)
        self.assertEqual(runs.get("notes/loop").build()["kind"], "loop")
        self.assertNotIn("name", runs.get("notes/loop").build())
        self.assertIs(runs.scan()["loop-a/loop"], runs.get("loop-a/loop"))


if __name__ == "__main__":
    unittest.main()
