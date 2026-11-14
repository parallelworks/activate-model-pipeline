"""Consistency of the committed configs and evaluation sets, and the checks that need no network."""
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import jsonschema

import _paths

ROOT = _paths.ROOT
HASH = re.compile(r"[0-9a-f]{40}")


class Configs(unittest.TestCase):
    def test_every_config_is_pinned_and_in_range(self):
        configs = sorted((ROOT / "configs").glob("*.json"))
        self.assertTrue(configs)
        for path in configs:
            with self.subTest(config=path.name):
                cfg = json.loads(path.read_text())
                self.assertEqual(path.stem, cfg["name"])
                self.assertRegex(cfg["revision"], HASH)
                self.assertIn(cfg["repo_id"].split("/")[0], cfg["approved_publishers"])
                for d in cfg["datasets"].values():
                    self.assertRegex(d["revision"], HASH)
                    self.assertTrue(d["files"])
                self.assertIn(cfg["tool_call_format"], ("granite_xml", "hermes_json"))
                self.assertTrue(0 <= cfg["heretic"]["max_refusal_rate"] <= 1)
                self.assertTrue(0 < cfg["finetune"]["tool_trace_fraction"] < 1)
                self.assertEqual(set(cfg["gate"]) - {"fallback_to_stock", "skip_edit_when_stock_within_limit"},
                                 {"max_tool_case_drop", "max_schema_invalid", "max_attempts",
                                  "max_domain_refusal_rate", "max_heldout_loss_increase"})
                self.assertIsInstance(cfg["gate"].get("fallback_to_stock", False), bool)
                self.assertIsInstance(cfg["gate"].get("skip_edit_when_stock_within_limit", False), bool)
                self.assertIsInstance(cfg["gate"]["max_attempts"], int)
                self.assertGreaterEqual(cfg["gate"]["max_attempts"], 1)


class EvalSets(unittest.TestCase):
    def test_tool_cases(self):
        cases = json.loads((ROOT / "evalsets" / "tool_calls.json").read_text())
        self.assertEqual(len({c["id"] for c in cases}), len(cases))
        for c in cases:
            with self.subTest(case=c["id"]):
                names = set()
                for t in c["tools"]:
                    jsonschema.Draft202012Validator.check_schema(t["function"]["parameters"])
                    names.add(t["function"]["name"])
                for e in c["expected_calls"]:
                    self.assertIn(e["name"], names)
                self.assertEqual(c["messages"][-1]["role"] in ("user", "tool"), True)

    def test_domain_prompts(self):
        rows = [json.loads(x) for x in (ROOT / "evalsets" / "domain_refusal.jsonl").read_text().splitlines()]
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        self.assertTrue(all(r["prompt"].strip() and r["cat"] for r in rows))


class IntakeRejects(unittest.TestCase):
    """The publisher and revision rules run before any network call."""

    def run_intake(self, **changes):
        cfg = json.loads((ROOT / "configs" / "granite-4.2-3b.json").read_text())
        cfg.update(changes, name="intake-reject-test")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.json"
            path.write_text(json.dumps(cfg))
            return subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "01_intake.py"), str(path)],
                                  capture_output=True, text=True, timeout=120)

    def tearDown(self):
        leftover = ROOT / "runs" / "intake-reject-test"
        if leftover.is_dir() and not any(leftover.iterdir()):
            leftover.rmdir()

    def test_unapproved_publisher(self):
        r = self.run_intake(repo_id="unknown-publisher/some-model")
        self.assertEqual(r.returncode, 1)
        self.assertIn("REJECT: publisher unknown-publisher is not on the approved list", r.stderr)

    def test_branch_name_in_place_of_a_commit_hash(self):
        r = self.run_intake(revision="main")
        self.assertEqual(r.returncode, 1)
        self.assertIn("revision must be a full 40-character commit hash", r.stderr)
        self.assertIn("REJECT: ibm-granite/granite-4.2-3b", r.stderr)


class Runner(unittest.TestCase):
    def test_unknown_stage_exits_2(self):
        r = subprocess.run([str(ROOT / "run_pipeline.sh"), "configs/granite-4.2-3b.json", "0", "bogus"],
                           cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2)
        self.assertIn("unknown stage", r.stdout)

    def test_stage_before_the_start_stage_is_skipped(self):
        r = subprocess.run([str(ROOT / "run_pipeline.sh"), "configs/granite-4.2-3b.json", "0", "report", "intake"],
                           cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0)
        self.assertIn("stage intake skipped", r.stdout)


if __name__ == "__main__":
    unittest.main()
