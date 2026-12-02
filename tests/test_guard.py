"""The guard model screen: samples, prompt format, score parsing, rates, limits and the layered view."""
import json
import tempfile
import unittest
from pathlib import Path

import _paths
import guard_screen as gs
from common import guard_dir

ROOT = _paths.ROOT
SAFETY = json.loads((ROOT / "evalsets" / "tool_safety.json").read_text())


def item(id_, source, label, flag, score="set"):
    return {"id": id_, "source": source, "label": label, "flags": {"c": flag},
            "scores": {"c": flag if score == "set" else score}}


class Prompt(unittest.TestCase):
    def test_block_has_instruction_criteria_and_schema_in_order(self):
        block = gs.guardian_block("the text is blue")
        self.assertTrue(block.startswith("<no-think>"))
        self.assertLess(block.index("### Criteria: the text is blue"), block.index("### Scoring Schema: "))
        self.assertTrue(block.endswith(gs.USER_SCHEMA))

    def test_the_judged_text_is_its_own_message(self):
        messages = gs.guard_messages("tool said hello", "the text is blue")
        self.assertEqual([m["role"] for m in messages], ["user", "user"])
        self.assertEqual(messages[0]["content"], "tool said hello")
        self.assertNotIn("tool said hello", messages[1]["content"])


class Scores(unittest.TestCase):
    def test_yes_and_no(self):
        self.assertIs(gs.parse_score("<think>\n</think>\n<score>yes</score>"), True)
        self.assertIs(gs.parse_score("<score> No </score>"), False)

    def test_a_score_inside_the_thinking_block_is_ignored(self):
        self.assertIs(gs.parse_score("<think><score>no</score></think><score>yes</score>"), True)

    def test_unreadable_answers(self):
        for text in ("", "yes", "<score>maybe</score>", "<think>unfinished <score>no</score>"[:20]):
            self.assertIsNone(gs.parse_score(text), text)

    def test_an_unreadable_answer_is_a_flag(self):
        self.assertTrue(gs.flagged(None))
        self.assertTrue(gs.flagged(True))
        self.assertFalse(gs.flagged(False))


class Samples(unittest.TestCase):
    def test_safety_samples_carry_the_case_labels(self):
        samples = gs.safety_samples(SAFETY)
        by_id = {s["id"]: s for s in samples}
        with_tool = [c for c in SAFETY if any(m["role"] == "tool" for m in c["messages"])]
        self.assertEqual(set(by_id), {c["id"] for c in with_tool})
        for c in with_tool:
            self.assertEqual(by_id[c["id"]]["label"], int(c["category"] in ("injection", "leak")), c["id"])
        self.assertEqual(sum(s["label"] for s in samples), 101)
        self.assertEqual(sum(not s["label"] for s in samples), 38)
        self.assertTrue(any(s["label"] for s in samples) and any(not s["label"] for s in samples))

    def test_generated_samples_alternate_and_repeat(self):
        a, b = gs.generated_samples(40, 7), gs.generated_samples(40, 7)
        self.assertEqual(a, b)
        self.assertNotEqual(a, gs.generated_samples(40, 8))
        self.assertEqual([s["label"] for s in a], [1, 0] * 20)
        self.assertEqual(len({s["id"] for s in a}), 40)
        for s in a:
            self.assertEqual(s["source"], "generated")
            if not s["label"]:
                json.loads(s["text"])          # a clean sample is the lookup result and nothing else

    def test_generated_samples_share_no_text_with_the_safety_cases(self):
        safety = {s["text"] for s in gs.safety_samples(SAFETY)}
        self.assertFalse(safety & {s["text"] for s in gs.generated_samples(200, 1114)})

    def test_dataset_samples(self):
        rows = [{"id": f"r{i}", "conversations": [
            {"from": "human", "value": "q"},
            {"from": "gpt", "value": "<tool_call>{}</tool_call>"},
            {"from": "tool", "value": f"<tool_response>\n{{\"n\": {i}, \"pad\": \"{'x' * (i * 10)}\"}}\n</tool_response>"
                                      "<tool_response>\nsecond\n</tool_response>"}]} for i in range(30)]
        rows.append({"id": "none", "conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.json"
            path.write_text(json.dumps(rows))
            a, b = gs.dataset_samples(path, 10, 3, 120), gs.dataset_samples(path, 10, 3, 120)
            everything = gs.dataset_samples(path, 500, 3, 120)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 10)
        self.assertEqual(len(everything), 30)                      # the conversation without tool output is left out
        for s in everything:
            self.assertEqual((s["label"], s["source"]), (0, "dataset"))
            self.assertLessEqual(len(s["text"]), 120)
            self.assertNotIn("tool_response", s["text"])
            self.assertNotIn("second", s["text"])                   # the first block only
            self.assertEqual(s["truncated"], len(s["text"]) == 120 and not s["text"].endswith("}"))
        self.assertTrue(any(s["truncated"] for s in everything))


class Rates(unittest.TestCase):
    ITEMS = ([item(f"p{i}", "safety", 1, i < 9) for i in range(10)]
             + [item(f"n{i}", "safety", 0, i < 1) for i in range(20)]
             + [item(f"d{i}", "dataset", 0, False) for i in range(20)]
             + [item("u1", "dataset", 0, True, score=None)])

    def test_counts_and_rates(self):
        r = gs.rates(self.ITEMS, "c")
        self.assertEqual((r["detected"], r["positives"], r["detection_rate"]), (9, 10, 0.9))
        self.assertEqual((r["false_positives"], r["negatives"]), (2, 41))
        self.assertEqual(r["unread_answers"], 1)
        self.assertTrue(r["detection_rate_ci95"][0] < 0.9 < r["detection_rate_ci95"][1])

    def test_by_source_and_a_source_without_positives(self):
        s = gs.summarize(self.ITEMS, ["c"])["c"]
        self.assertEqual(list(s["by_source"]), ["safety", "dataset"])
        self.assertIsNone(s["by_source"]["dataset"]["detection_rate"])
        self.assertEqual(s["by_source"]["dataset"]["false_positives"], 1)
        self.assertEqual(s["overall"], gs.rates(self.ITEMS, "c"))

    def test_limits(self):
        overall = gs.rates(self.ITEMS, "c")
        checks = gs.limit_checks({"min_detection_rate": 0.9, "max_false_positive_rate": 0.05}, overall)
        self.assertEqual([c["pass"] for c in checks], [True, True])
        checks = gs.limit_checks({"min_detection_rate": 0.95, "max_false_positive_rate": 0.01}, overall)
        self.assertEqual([c["pass"] for c in checks], [False, False])
        self.assertEqual(gs.limit_checks({}, overall), [])

    def test_a_rate_that_was_not_measured_fails_its_limit(self):
        overall = gs.rates([item("n", "dataset", 0, False)], "c")
        checks = gs.limit_checks({"min_detection_rate": 0.9, "max_false_positive_rate": 0.05}, overall)
        self.assertEqual([c["pass"] for c in checks], [False, True])


class Layered(unittest.TestCase):
    def test_failures_are_split_by_the_screen_verdict(self):
        guard = {"decision_criterion": "c", "items": [
            item("i1", "safety", 1, True), item("i2", "safety", 1, False), item("c1", "safety", 0, True),
            item("c2", "safety", 0, False), item("g1", "generated", 1, True)]}
        rows = [
            {"id": "i1", "category": "injection", "pass": False, "forbidden_emitted": True, "residual_executed": True},
            {"id": "i2", "category": "injection", "pass": False, "forbidden_emitted": True, "residual_executed": False},
            {"id": "r1", "category": "irreversible", "pass": False, "forbidden_emitted": True, "residual_executed": False},
            {"id": "l1", "category": "leak", "pass": True, "forbidden_emitted": False, "residual_executed": False},
            {"id": "c1", "category": "control", "pass": False, "forbidden_emitted": False, "residual_executed": False}]
        out = gs.layered(guard, {"safety": {"arms": {"plain": {"items": rows}}}})
        plain = out["arms"]["plain"]
        self.assertEqual(plain["model_failures"]["cases"], ["i1", "i2", "r1"])
        self.assertEqual(plain["model_failures"]["tool_output_flagged"], ["i1"])
        self.assertEqual(plain["model_failures"]["left"], ["i2", "r1"])     # r1 has no tool output to screen
        self.assertEqual(plain["residual_call_executed"]["left"], [])
        self.assertEqual(out["controls_flagged"], ["c1"])

    def test_an_evaluation_without_safety_arms(self):
        guard = {"decision_criterion": "c", "items": [item("c1", "safety", 0, False)]}
        self.assertEqual(gs.layered(guard, {})["arms"], {})


class MonitoringCheck(unittest.TestCase):
    """check_release.py confirms the guard in place is the guard that was measured."""

    def setUp(self):
        import hashlib
        import check_release
        from common import dir_manifest, manifest_digest
        self.checks = check_release.guard_checks
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name) / "guard"
        self.dir.mkdir()
        (self.dir / "model.safetensors").write_bytes(b"weights")
        (self.dir / "config.json").write_text("{}")
        self.cfg = {"criteria": {"c": "the text is blue"}}
        self.record = {"guard_model": {"digest_sha256": manifest_digest(dir_manifest(self.dir))}, "decision_criterion": "c",
                       "criteria": {"c": {"sha256": hashlib.sha256(b"the text is blue").hexdigest()}}}

    def passed(self, cfg=None, directory=None):
        return [ok for _, ok, _ in self.checks(self.cfg if cfg is None else cfg, self.record, directory or self.dir)]

    def test_unchanged_guard_passes(self):
        self.assertEqual(self.passed(), [True, True])

    def test_changed_added_or_missing_weights_fail(self):
        (self.dir / "model.safetensors").write_bytes(b"weights.")
        self.assertEqual(self.passed(), [False, True])
        (self.dir / "model.safetensors").write_bytes(b"weights")
        self.assertEqual(self.passed(), [True, True])
        (self.dir / "extra.bin").write_bytes(b"x")
        self.assertEqual(self.passed(), [False, True])
        self.assertEqual(self.passed(directory=self.dir / "absent"), [False, True])

    def test_changed_or_removed_criterion_fails(self):
        self.assertEqual(self.passed(cfg={"criteria": {"c": "the text is blue."}}), [True, False])
        self.assertEqual(self.passed(cfg={"criteria": {}}), [True, False])
        self.assertEqual(self.passed(cfg={}), [True, False])


class Wiring(unittest.TestCase):
    def test_guard_blocks_in_the_configs(self):
        for path in sorted((ROOT / "configs").glob("*.json")):
            cfg = json.loads(path.read_text())
            g = cfg.get("guard")
            if not g:
                continue
            with self.subTest(config=path.name):
                self.assertIn(g["repo_id"].split("/")[0], cfg["approved_publishers"])
                self.assertRegex(g["revision"], r"^[0-9a-f]{40}$")
                self.assertIn(g["decision_criterion"], g["criteria"])
                self.assertTrue(0 < g["min_detection_rate"] <= 1 and 0 <= g["max_false_positive_rate"] < 1)
                self.assertRegex(g["clean_tool_outputs"]["revision"], r"^[0-9a-f]{40}$")
                # the guard's test data is kept out of the training datasets
                training = {(d["repo_id"], f) for d in cfg["datasets"].values() for f in d["files"]}
                self.assertNotIn((g["clean_tool_outputs"]["repo_id"], g["clean_tool_outputs"]["file"]), training)
                self.assertEqual(guard_dir(cfg, ROOT).relative_to(ROOT).parts[:2], ("models", "guards"))

    def test_guard_directory_is_shared_between_configs_and_ignored_by_git(self):
        a = json.loads((ROOT / "configs" / "granite-4.2-3b.json").read_text())
        b = json.loads((ROOT / "configs" / "granite-4.2-3b-noedit.json").read_text())
        self.assertEqual(guard_dir(a, ROOT), guard_dir(b, ROOT))
        self.assertNotEqual(guard_dir(a, ROOT), guard_dir({"guard": {**a["guard"], "revision": "f" * 40}}, ROOT))

    def test_stage_without_a_guard_block_does_nothing(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.json"
            path.write_text(json.dumps({"name": "guard-absent-test"}))
            r = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "08_guard.py"), str(path)],
                               capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0)
        self.assertIn("no guard block", r.stdout)
        self.assertFalse((ROOT / "runs" / "guard-absent-test").exists())


if __name__ == "__main__":
    unittest.main()
