"""Run options applied to a model config (scripts/run_options.py)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import _paths
import run_options

CFG = {"name": "m", "gate": {"max_attempts": 4}, "heretic": {"n_trials": 40, "n_startup_trials": 15},
       "finetune": {"max_steps": 300}}


class Apply(unittest.TestCase):
    def test_no_options_leave_the_config_as_written(self):
        for env in ({}, {"PIPELINE_EDIT": "", "PIPELINE_HERETIC_TRIALS": "0", "PIPELINE_FINETUNE": "on",
                         "PIPELINE_FINETUNE_STEPS": ""}):
            self.assertEqual(run_options.apply(CFG, env), (CFG, []))

    def test_the_config_passed_in_is_not_changed(self):
        before = json.dumps(CFG)
        run_options.apply(CFG, {"PIPELINE_EDIT": "always", "PIPELINE_HERETIC_TRIALS": "8", "PIPELINE_FINETUNE_STEPS": "20"})
        self.assertEqual(json.dumps(CFG), before)

    def test_edit_mode_is_written_to_the_gate_block(self):
        for mode in ("always", "never"):
            cfg, skip = run_options.apply(CFG, {"PIPELINE_EDIT": f" {mode.upper()} "})
            self.assertEqual((cfg["gate"]["edit"], cfg["run_options"], skip), (mode, {"edit": mode}, []))
        self.assertNotIn("edit", run_options.apply(CFG, {"PIPELINE_EDIT": "auto"})[0]["gate"])

    def test_trials_keep_the_share_of_startup_trials(self):
        cfg, _ = run_options.apply(CFG, {"PIPELINE_HERETIC_TRIALS": "8"})
        self.assertEqual((cfg["heretic"]["n_trials"], cfg["heretic"]["n_startup_trials"]), (8, 3))
        cfg, _ = run_options.apply(CFG, {"PIPELINE_HERETIC_TRIALS": "1"})
        self.assertEqual((cfg["heretic"]["n_trials"], cfg["heretic"]["n_startup_trials"]), (1, 1))
        self.assertEqual(cfg["run_options"], {"heretic_trials": 1})

    def test_steps_replace_the_config_value(self):
        cfg, _ = run_options.apply(CFG, {"PIPELINE_FINETUNE_STEPS": "20"})
        self.assertEqual((cfg["finetune"]["max_steps"], cfg["run_options"]), (20, {"finetune_steps": 20}))

    def test_finetune_off_skips_every_stage_between_the_gate_and_the_report(self):
        cfg, skip = run_options.apply(CFG, {"PIPELINE_FINETUNE": "off"})
        self.assertEqual(skip, ["finetune", "final", "guard", "release", "monitor"])
        self.assertEqual(cfg["run_options"], {"finetune": "off"})

    def test_the_held_back_file_is_set_and_only_its_name_is_recorded(self):
        cfg, skip = run_options.apply(CFG, {"PIPELINE_HELDBACK_REFUSAL": " ~/private/held.jsonl "})
        self.assertEqual((cfg["eval"]["heldback_refusal"], cfg["run_options"], skip),
                         ("~/private/held.jsonl", {"heldback_refusal": "held.jsonl"}, []))
        self.assertNotIn("eval", CFG)
        kept = {**CFG, "eval": {"batch_size": 2, "heldback_refusal": "other.jsonl"}}
        self.assertEqual(run_options.apply(kept, {"PIPELINE_HELDBACK_REFUSAL": "/data/held.jsonl"})[0]["eval"],
                         {"batch_size": 2, "heldback_refusal": "/data/held.jsonl"})
        self.assertEqual(run_options.apply(kept, {"PIPELINE_HELDBACK_REFUSAL": ""}), (kept, []))

    def test_values_outside_the_options_are_refused(self):
        for env in ({"PIPELINE_EDIT": "sometimes"}, {"PIPELINE_HERETIC_TRIALS": "undefined"},
                    {"PIPELINE_HERETIC_TRIALS": "-1"}, {"PIPELINE_FINETUNE_STEPS": "2.5"}, {"PIPELINE_FINETUNE": "yes"}):
            with self.subTest(env=env), self.assertRaises(ValueError):
                run_options.apply(CFG, env)


class Script(unittest.TestCase):
    def run_script(self, tmp, **env):
        src, dest = Path(tmp) / "cfg.json", Path(tmp) / "run_config.json"
        src.write_text(json.dumps(CFG))
        r = subprocess.run([sys.executable, "-I", str(_paths.ROOT / "scripts" / "run_options.py"), str(src), str(dest)],
                           capture_output=True, text=True, timeout=60, env=env)
        return r, dest

    def test_writes_the_run_config_and_prints_the_skipped_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            r, dest = self.run_script(tmp, PIPELINE_FINETUNE="off", PIPELINE_EDIT="always")
            self.assertEqual((r.returncode, r.stdout.strip()), (0, "finetune final guard release monitor"))
            self.assertEqual(json.loads(dest.read_text())["run_options"], {"edit": "always", "finetune": "off"})

    def test_a_bad_value_exits_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            r, dest = self.run_script(tmp, PIPELINE_EDIT="sometimes")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("run options: PIPELINE_EDIT must be one of auto, always, never", r.stderr)
            self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main()
