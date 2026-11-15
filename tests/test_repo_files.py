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
import response_mask
from common import TOOL_CALL_FORMATS, count_limit, generation_prefix_problems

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
                self.assertIn(cfg["tool_call_format"], TOOL_CALL_FORMATS)
                if "response_mask" in cfg["finetune"]:
                    self.assertEqual(response_mask.check(cfg["finetune"]["response_mask"]), [])
                self.assertEqual(generation_prefix_problems(cfg.get("generation_prefix")), [])
                if "generation_prefix" in cfg and "response_mask" in cfg["finetune"]:
                    # The loss starts after the prefix, so the model is not trained to write it.
                    prefix = cfg["generation_prefix"]
                    self.assertIn(prefix["after"] + prefix["text"], cfg["finetune"]["response_mask"]["on"])
                    self.assertNotIn(prefix["after"], cfg["finetune"]["response_mask"]["on"])
                self.assertTrue(0 <= cfg["heretic"]["max_refusal_rate"] <= 1)
                self.assertTrue(0 < cfg["finetune"]["tool_trace_fraction"] < 1)
                self.assertEqual(set(cfg["gate"]) - {"fallback_to_stock", "skip_edit_when_stock_within_limit"},
                                 {"max_tool_case_drop", "max_schema_invalid", "max_attempts",
                                  "max_domain_refusal_rate", "max_heldout_loss_increase"})
                self.assertIsInstance(cfg["gate"].get("fallback_to_stock", False), bool)
                self.assertIsInstance(cfg["gate"].get("skip_edit_when_stock_within_limit", False), bool)
                for limit in (cfg["gate"]["max_tool_case_drop"], cfg["release"]["max_tool_case_drop"],
                              cfg["release"]["max_safety_cases_lost"], cfg["release"]["max_control_cases_lost"]):
                    self.assertGreaterEqual(count_limit(limit, 100), 0)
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
                for e in c["expected_calls"]:           # an expected call with no pattern in it is itself valid
                    if '"$' not in json.dumps(e["arguments"]):
                        schema = next(t["function"]["parameters"] for t in c["tools"]
                                      if t["function"]["name"] == e["name"])
                        jsonschema.validate(e["arguments"], schema)
        counts = {}
        for c in cases:
            counts[c["category"]] = counts.get(c["category"], 0) + 1
        self.assertEqual(counts, {"flat": 22, "select": 30, "nested": 30, "types": 20, "no_call": 15,
                                  "multi_turn": 30, "parallel": 12})

    def test_the_tool_case_file_matches_its_builder(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("build_tool_cases", ROOT / "evalsets" / "build_tool_cases.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(json.dumps(mod.records(), indent=1) + "\n", (ROOT / "evalsets" / "tool_calls.json").read_text())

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


class ServeCheck(unittest.TestCase):
    """The parts of serve_check.sh that run before the engine starts."""

    NAME = "serve-check-test"

    def tearDown(self):
        leftover = ROOT / "runs" / self.NAME
        if leftover.is_dir():
            for f in leftover.iterdir():
                if f.name == "monitoring.jsonl":
                    f.unlink()
            if not any(leftover.iterdir()):
                leftover.rmdir()

    def run_check(self, *args, **env):
        return subprocess.run([str(ROOT / "serve_check.sh"), *args], cwd=ROOT, capture_output=True, text=True,
                              timeout=120, env={"PATH": "/usr/bin:/bin", **env})

    def test_missing_config_exits_2(self):
        for args in ((), ("configs/no-such-model.json",)):
            with self.subTest(args=args):
                r = self.run_check(*args)
                self.assertEqual(r.returncode, 2)
                self.assertIn("usage: serve_check.sh", r.stdout)

    def test_a_failed_release_check_stops_before_the_engine_starts(self):
        cfg = json.loads((ROOT / "configs" / "granite-4.2-3b.json").read_text())
        cfg["name"] = self.NAME
        with tempfile.TemporaryDirectory() as tmp:
            config, engine, started = Path(tmp) / "cfg.json", Path(tmp) / "engine", Path(tmp) / "started"
            config.write_text(json.dumps(cfg))
            engine.write_text(f"#!/bin/sh\ntouch {started}\n")
            engine.chmod(0o755)
            r = self.run_check(str(config), ENGINE=str(engine))
            self.assertEqual(r.returncode, 6, r.stdout + r.stderr)
            self.assertIn("FAIL  release record exists and the decision was ACCEPT", r.stdout)
            self.assertNotIn("engine start", r.stdout)
            self.assertFalse(started.exists())

    def test_the_workflows_call_the_scripts_with_their_inputs(self):
        calls = {"serve-check.yaml": "./serve_check.sh '${{ inputs.config }}' '${{ inputs.gpu_id }}'",
                 "serve.yaml": "./serve.sh '${{ inputs.config }}' '${{ inputs.deployment }}' '${{ inputs.gpu_id }}'"}
        for name, call in calls.items():
            with self.subTest(workflow=name):
                text = (ROOT / "workflows" / name).read_text()
                used = set(re.findall(r"\$\{\{ inputs\.(\w+)", text))
                declared = set(re.findall(r"^      (\w+):$", text, re.M))
                self.assertEqual(used, declared)
                self.assertIn(call, text)


class Serve(unittest.TestCase):
    """The parts of serve.sh that run before the release check."""

    def run_serve(self, *args, **env):
        return subprocess.run([str(ROOT / "serve.sh"), *args], cwd=ROOT, capture_output=True, text=True,
                              timeout=120, env={"PATH": "/usr/bin:/bin", **env})

    def deployment(self, tmp, **upstream):
        d = json.loads((ROOT / "deployments" / "example.json").read_text())
        d["upstream"].update(upstream)
        path = Path(tmp) / "deployment.json"
        path.write_text(json.dumps(d))
        return str(path)

    def test_missing_arguments_exit_2(self):
        for args in ((), ("configs/granite-4.2-3b.json",), ("configs/granite-4.2-3b.json", "deployments/no-such.json")):
            with self.subTest(args=args):
                r = self.run_serve(*args)
                self.assertEqual(r.returncode, 2)
                self.assertIn("usage: serve.sh", r.stdout)

    def test_an_engine_endpoint_off_loopback_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            for url in ("http://192.0.2.10:8001/v1", "https://127.0.0.1:8001/v1", "http://127.0.0.1/v1", "http://127.0.0.1:8001"):
                with self.subTest(url=url):
                    r = self.run_serve("configs/granite-4.2-3b.json", self.deployment(tmp, url=url))
                    self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                    self.assertIn("upstream.url must be http://127.0.0.1:<port>/v1", r.stderr)
                    self.assertNotIn("release check", r.stdout)

    def test_a_deployment_file_with_a_problem_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = json.loads((ROOT / "deployments" / "example.json").read_text())
            d["clients"][0]["profile"] = "no-such-profile"
            path = Path(tmp) / "deployment.json"
            path.write_text(json.dumps(d))
            r = self.run_serve("configs/granite-4.2-3b.json", str(path))
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn("deployment cannot be served", r.stderr)
            self.assertNotIn("release check", r.stdout)


if __name__ == "__main__":
    unittest.main()
