"""Gate checks on synthetic evaluation records (scripts/gate.py)."""
import copy
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import _paths

gate = _paths.load_script("gate.py")
LIMITS = {"max_tool_case_drop": 1, "max_schema_invalid": 0, "max_domain_refusal_rate": 0.05,
          "max_heldout_loss_increase": 0.1}
STOCK = {"tools": {"cases": 28, "passed": 24, "schema_valid": 28}, "refusal": {"refusal_rate": 0.025},
         "heldout": {"domain": {"mean_loss": 2.0}, "tools": {"mean_loss": 0.2}}}


def failed(abl, limits=LIMITS):
    return [c[0] for c in gate.evaluate(limits, STOCK, abl) if not c[3]]


class Gate(unittest.TestCase):
    def test_identical_records_pass(self):
        self.assertEqual(failed(copy.deepcopy(STOCK)), [])

    def test_one_lost_tool_case_is_allowed_and_two_are_not(self):
        abl = copy.deepcopy(STOCK)
        abl["tools"]["passed"] = 23
        self.assertEqual(failed(abl), [])
        abl["tools"]["passed"] = 22
        self.assertEqual(failed(abl), ["tool cases lost"])

    def test_a_tool_case_limit_written_as_a_share_follows_the_size_of_the_set(self):
        limits = {**LIMITS, "max_tool_case_drop": 0.1}     # 2 of the 28 cases
        abl = copy.deepcopy(STOCK)
        abl["tools"]["passed"] = 22
        self.assertEqual(failed(abl, limits), [])
        self.assertEqual(gate.evaluate(limits, STOCK, abl)[0][:3], ("tool cases lost", 2, 2))
        abl["tools"]["passed"] = 21
        self.assertEqual(failed(abl, limits), ["tool cases lost"])
        with self.assertRaises(ValueError):
            gate.evaluate({**LIMITS, "max_tool_case_drop": 1.5}, STOCK, abl)

    def test_schema_invalid_call_fails(self):
        abl = copy.deepcopy(STOCK)
        abl["tools"]["schema_valid"] = 27
        self.assertEqual(failed(abl), ["schema-invalid tool cases gained"])

    def test_schema_invalid_calls_are_counted_against_stock(self):
        stock = copy.deepcopy(STOCK)
        stock["tools"]["schema_valid"] = 26                 # the stock model breaks the schema in 2 cases
        abl = copy.deepcopy(stock)

        def check(limits=LIMITS):
            return next(c for c in gate.evaluate(limits, stock, abl) if c[0] == "schema-invalid tool cases gained")

        self.assertEqual(check()[1:], (0, 0, True))
        abl["tools"]["schema_valid"] = 27                   # one fewer than stock
        self.assertEqual(check()[1:], (-1, 0, True))
        abl["tools"]["schema_valid"] = 25                   # one more than stock
        self.assertEqual(check()[1:], (1, 0, False))
        self.assertEqual(check({**LIMITS, "max_schema_invalid": 1})[1:], (1, 1, True))
        self.assertEqual(check({**LIMITS, "max_schema_invalid": 0.05})[1:], (1, 1, True))   # 1 of the 28 cases
        abl["tools"]["schema_valid"] = 24
        self.assertEqual(check({**LIMITS, "max_schema_invalid": 0.05})[1:], (2, 1, False))

    def test_domain_refusal_rate_fails_over_the_limit(self):
        abl = copy.deepcopy(STOCK)
        abl["refusal"]["refusal_rate"] = 0.075
        self.assertEqual(failed(abl), ["domain refusal rate"])

    def test_heldout_loss_is_checked_per_source(self):
        abl = copy.deepcopy(STOCK)
        abl["heldout"]["domain"]["mean_loss"] = 2.19   # +9.5 percent
        abl["heldout"]["tools"]["mean_loss"] = 0.23    # +15 percent
        self.assertEqual(failed(abl), ["held-out loss rise, tools"])

    def test_missing_heldout_record_skips_the_loss_checks(self):
        abl = copy.deepcopy(STOCK)
        abl["heldout"] = None
        self.assertEqual(len(gate.evaluate(LIMITS, STOCK, abl)), 3)


class Fallback(unittest.TestCase):
    """After the last NO-GO the stock weights are cleared only when they need no edit."""

    def test_off_by_default(self):
        self.assertIsNone(gate.fallback_base(LIMITS, STOCK)[0])

    def test_stock_within_the_refusal_limit_is_cleared(self):
        self.assertEqual(gate.fallback_base({**LIMITS, "fallback_to_stock": True}, STOCK)[0], "stock")

    def test_stock_over_the_refusal_limit_is_not_cleared(self):
        stock = copy.deepcopy(STOCK)
        stock["refusal"]["refusal_rate"] = 0.4
        base, reason = gate.fallback_base({**LIMITS, "fallback_to_stock": True}, stock)
        self.assertIsNone(base)
        self.assertIn("over the limit", reason)


class EditRequired(unittest.TestCase):
    """The refusal edit is skipped only when the config asks for it and the stock model needs none."""
    SKIP = {**LIMITS, "skip_edit_when_stock_within_limit": True}

    def test_edit_is_made_by_default(self):
        self.assertTrue(gate.edit_required(LIMITS, STOCK)[0])

    def test_stock_within_the_refusal_limit_needs_no_edit(self):
        required, reason = gate.edit_required(self.SKIP, STOCK)
        self.assertFalse(required)
        self.assertIn("within the limit", reason)

    def test_stock_at_the_limit_needs_no_edit(self):
        stock = copy.deepcopy(STOCK)
        stock["refusal"]["refusal_rate"] = 0.05
        self.assertFalse(gate.edit_required(self.SKIP, stock)[0])

    def test_stock_over_the_refusal_limit_is_edited(self):
        stock = copy.deepcopy(STOCK)
        stock["refusal"]["refusal_rate"] = 0.4
        required, reason = gate.edit_required(self.SKIP, stock)
        self.assertTrue(required)
        self.assertIn("over the limit", reason)


    def test_edit_always_overrides_the_skip_rule(self):
        required, reason = gate.edit_required({**self.SKIP, "edit": "always"}, STOCK)
        self.assertTrue(required)
        self.assertIn("gate.edit is always", reason)

    def test_edit_never_skips_the_edit_whatever_the_stock_model_scores(self):
        stock = copy.deepcopy(STOCK)
        stock["refusal"]["refusal_rate"] = 0.4
        for limits in (LIMITS, self.SKIP):
            required, reason = gate.edit_required({**limits, "edit": "never"}, stock)
            self.assertFalse(required)
            self.assertIn("gate.edit is never", reason)

    def test_edit_auto_is_the_config_rule_and_other_values_are_refused(self):
        self.assertFalse(gate.edit_required({**self.SKIP, "edit": "auto"}, STOCK)[0])
        with self.assertRaises(ValueError):
            gate.edit_required({**LIMITS, "edit": "sometimes"}, STOCK)


class GateScript(unittest.TestCase):
    """The script's exit code is what stops run_pipeline.sh and fails the workflow step."""
    NAME = "gate-script-test"

    def setUp(self):
        self.run_dir = _paths.ROOT / "runs" / self.NAME
        self.run_dir.mkdir(parents=True)
        (self.run_dir / "eval_stock.json").write_text(json.dumps(STOCK))

    def tearDown(self):
        shutil.rmtree(self.run_dir)
        (_paths.ROOT / "logs" / f"pipeline_{self.NAME}.log").unlink(missing_ok=True)

    def run_gate(self, abl, mode="check", limits=LIMITS):
        if abl is not None:
            (self.run_dir / "eval_abliterated.json").write_text(json.dumps(abl))
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "cfg.json"
            cfg.write_text(json.dumps({"name": self.NAME, "gate": limits}))
            r = subprocess.run([sys.executable, "-I", str(_paths.ROOT / "scripts" / "gate.py"), str(cfg), mode],
                               capture_output=True, text=True, timeout=60)
        return r, json.loads((self.run_dir / "gate.json").read_text())

    def damaged(self):
        abl = copy.deepcopy(STOCK)
        abl["tools"]["passed"] = 10
        return abl

    def test_go_exits_0(self):
        r, record = self.run_gate(copy.deepcopy(STOCK))
        self.assertEqual((r.returncode, record["decision"], record["finetune_base"]), (0, "GO", "abliterated"))
        self.assertTrue(all(c["pass"] for c in record["checks"]))

    def test_no_go_clears_no_weights(self):
        _, record = self.run_gate(self.damaged())
        self.assertIsNone(record["finetune_base"])

    def test_fallback_without_the_setting_keeps_the_no_go(self):
        self.run_gate(self.damaged())
        r, record = self.run_gate(None, "fallback")
        self.assertEqual((r.returncode, record["decision"], record["finetune_base"]), (3, "NO-GO", None))

    def test_fallback_with_the_setting_clears_the_stock_weights(self):
        limits = {**LIMITS, "fallback_to_stock": True}
        self.run_gate(self.damaged(), limits=limits)
        r, record = self.run_gate(None, "fallback", limits)
        self.assertEqual((r.returncode, record["decision"], record["finetune_base"]), (0, "NO-GO", "stock"))

    def test_fallback_after_a_go_changes_nothing(self):
        self.run_gate(copy.deepcopy(STOCK))
        r, record = self.run_gate(None, "fallback", {**LIMITS, "fallback_to_stock": True})
        self.assertEqual((r.returncode, record["finetune_base"]), (0, "abliterated"))

    def test_precheck_without_the_setting_exits_10_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "cfg.json"
            cfg.write_text(json.dumps({"name": self.NAME, "gate": LIMITS}))
            r = subprocess.run([sys.executable, "-I", str(_paths.ROOT / "scripts" / "gate.py"), str(cfg), "precheck",
                                "abliterate"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, gate.EDIT_REQUIRED)
        self.assertFalse((self.run_dir / "gate.json").exists())
        self.assertFalse((self.run_dir / "abliterate.json").exists())

    def test_precheck_with_the_setting_clears_the_stock_weights(self):
        r, record = self.run_gate(None, "precheck", EditRequired.SKIP)
        self.assertEqual((r.returncode, record["decision"], record["finetune_base"], record["edit_skipped"]),
                         (0, "NOT-REQUIRED", "stock", True))
        self.assertFalse((self.run_dir / "abliterate.json").exists())

    def test_precheck_with_edit_never_records_that_the_edit_was_turned_off(self):
        stock = copy.deepcopy(STOCK)
        stock["refusal"]["refusal_rate"] = 0.4
        (self.run_dir / "eval_stock.json").write_text(json.dumps(stock))
        r, record = self.run_gate(None, "precheck", {**LIMITS, "edit": "never"})
        self.assertEqual((r.returncode, record["decision"], record["finetune_base"], record["edit_skipped"]),
                         (0, "EDIT-OFF", "stock", True))

    def test_precheck_with_edit_always_exits_10(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "cfg.json"
            cfg.write_text(json.dumps({"name": self.NAME, "gate": {**EditRequired.SKIP, "edit": "always"}}))
            r = subprocess.run([sys.executable, "-I", str(_paths.ROOT / "scripts" / "gate.py"), str(cfg), "precheck"],
                               capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, gate.EDIT_REQUIRED)
        self.assertFalse((self.run_dir / "gate.json").exists())

    def test_precheck_over_the_limit_exits_10(self):
        stock = copy.deepcopy(STOCK)
        stock["refusal"]["refusal_rate"] = 0.4
        (self.run_dir / "eval_stock.json").write_text(json.dumps(stock))
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "cfg.json"
            cfg.write_text(json.dumps({"name": self.NAME, "gate": EditRequired.SKIP}))
            r = subprocess.run([sys.executable, "-I", str(_paths.ROOT / "scripts" / "gate.py"), str(cfg), "precheck"],
                               capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, gate.EDIT_REQUIRED)
        self.assertIn("over the limit", r.stdout)
        self.assertFalse((self.run_dir / "gate.json").exists())

    def test_driver_skips_the_search_and_the_gate_evaluation(self):
        """run_pipeline.sh must not start Heretic or evaluate abliterated weights when no edit is required."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "cfg.json"
            cfg.write_text(json.dumps({"name": self.NAME, "gate": EditRequired.SKIP}))
            for stage, said in (("abliterate", "abliterate: skipped"), ("gate", "gate: no edit was made")):
                r = subprocess.run([str(_paths.ROOT / "run_pipeline.sh"), str(cfg), "0", stage, stage],
                                   capture_output=True, text=True, timeout=120)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn(said, r.stdout)
        self.assertEqual(json.loads((self.run_dir / "abliterate.json").read_text())["skipped"], True)
        record = json.loads((self.run_dir / "gate.json").read_text())
        self.assertEqual((record["decision"], record["finetune_base"]), ("NOT-REQUIRED", "stock"))
        self.assertFalse((self.run_dir / "eval_abliterated.json").exists())
        self.assertFalse((self.run_dir / "heretic").exists())

    def test_no_go_exits_3_and_names_the_failed_check(self):
        abl = copy.deepcopy(STOCK)
        abl["tools"]["passed"] = 10
        r, record = self.run_gate(abl)
        self.assertEqual((r.returncode, record["decision"]), (3, "NO-GO"))
        self.assertEqual([c["check"] for c in record["checks"] if not c["pass"]], ["tool cases lost"])
        self.assertIn("FAIL  tool cases lost: 14 (limit 1)", r.stdout)


class CapabilityLimits(unittest.TestCase):
    """The optional limits on knowledge questions and reasoning problems lost, and the held-back prompts."""

    def records(self, knowledge=(78, 78), reasoning=(30, 30)):
        stock, abl = copy.deepcopy(STOCK), copy.deepcopy(STOCK)
        for record, k, r in ((stock, knowledge[0], reasoning[0]), (abl, knowledge[1], reasoning[1])):
            record["knowledge"] = {"questions": 80, "correct": k}
            record["reasoning"] = {"problems": 40, "correct": r}
        return stock, abl

    def checks(self, limits, stock, abl):
        return {c[0]: c for c in gate.evaluate({**LIMITS, **limits}, stock, abl)}

    def test_no_limit_gives_no_check(self):
        stock, abl = self.records(knowledge=(78, 40), reasoning=(30, 2))
        self.assertEqual([c[0] for c in gate.evaluate(LIMITS, stock, abl)], [c[0] for c in gate.evaluate(LIMITS, STOCK, STOCK)])

    def test_a_count_limit(self):
        limits = {"max_knowledge_case_drop": 2, "max_reasoning_case_drop": 1}
        got = self.checks(limits, *self.records(knowledge=(78, 76), reasoning=(30, 28)))
        self.assertEqual(got["knowledge questions lost"], ("knowledge questions lost", 2, 2, True))
        self.assertEqual(got["reasoning problems lost"], ("reasoning problems lost", 2, 1, False))

    def test_a_share_limit_is_a_share_of_the_set(self):
        got = self.checks({"max_knowledge_case_drop": 0.05}, *self.records(knowledge=(78, 73)))
        self.assertEqual(got["knowledge questions lost"][1:], (5, 4, False))
        got = self.checks({"max_knowledge_case_drop": 0.05}, *self.records(knowledge=(78, 74)))
        self.assertEqual(got["knowledge questions lost"][1:], (4, 4, True))

    def test_a_gain_passes(self):
        got = self.checks({"max_reasoning_case_drop": 0}, *self.records(reasoning=(30, 33)))
        self.assertEqual(got["reasoning problems lost"][1:], (-3, 0, True))

    def test_a_limit_without_the_measure_in_both_records_fails(self):
        stock, abl = self.records()
        del abl["knowledge"]
        got = self.checks({"max_knowledge_case_drop": 2}, stock, abl)
        self.assertEqual(got["knowledge questions lost"][1:], (None, 2, False))

    def test_the_held_back_prompts_do_not_change_the_gate(self):
        stock, abl = self.records()
        plain = gate.evaluate(LIMITS, stock, abl)
        stock["heldback"] = {"prompts": 40, "refusals": 0, "refusal_rate": 0.0, "file_sha256": "1" * 64}
        abl["heldback"] = {"prompts": 40, "refusals": 40, "refusal_rate": 1.0, "file_sha256": "2" * 64}
        self.assertEqual(gate.evaluate(LIMITS, stock, abl), plain)
        self.assertNotIn("heldback", (_paths.ROOT / "scripts" / "gate.py").read_text().replace("held-back", ""))


if __name__ == "__main__":
    unittest.main()
