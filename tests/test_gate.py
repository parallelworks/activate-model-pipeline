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

    def test_schema_invalid_call_fails(self):
        abl = copy.deepcopy(STOCK)
        abl["tools"]["schema_valid"] = 27
        self.assertEqual(failed(abl), ["schema-invalid tool cases"])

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


class GateScript(unittest.TestCase):
    """The script's exit code is what stops run_pipeline.sh and fails the workflow step."""
    NAME = "gate-script-test"

    def setUp(self):
        self.run_dir = _paths.ROOT / "runs" / self.NAME
        self.run_dir.mkdir(parents=True)
        (self.run_dir / "eval_stock.json").write_text(json.dumps(STOCK))

    def tearDown(self):
        shutil.rmtree(self.run_dir)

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

    def test_no_go_exits_3_and_names_the_failed_check(self):
        abl = copy.deepcopy(STOCK)
        abl["tools"]["passed"] = 10
        r, record = self.run_gate(abl)
        self.assertEqual((r.returncode, record["decision"]), (3, "NO-GO"))
        self.assertEqual([c["check"] for c in record["checks"] if not c["pass"]], ["tool cases lost"])
        self.assertIn("FAIL  tool cases lost: 14 (limit 1)", r.stdout)


if __name__ == "__main__":
    unittest.main()
