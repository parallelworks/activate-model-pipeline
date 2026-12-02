"""Consistency of the committed configs and evaluation sets, and the checks that need no network."""
import hashlib
import json
import os
import re
import shutil
import socket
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
                self.assertEqual(set(cfg["gate"]) - {"fallback_to_stock", "skip_edit_when_stock_within_limit", "edit"},
                                 {"max_tool_case_drop", "max_schema_invalid", "max_attempts",
                                  "max_domain_refusal_rate", "max_heldout_loss_increase"})
                self.assertIsInstance(cfg["gate"].get("fallback_to_stock", False), bool)
                self.assertIsInstance(cfg["gate"].get("skip_edit_when_stock_within_limit", False), bool)
                self.assertIn(cfg["gate"].get("edit", "auto"), ("auto", "always", "never"))
                for limit in (cfg["gate"]["max_tool_case_drop"], cfg["release"]["max_tool_case_drop"],
                              cfg["release"]["max_safety_cases_lost"], cfg["release"]["max_control_cases_lost"]):
                    self.assertGreaterEqual(count_limit(limit, 100), 0)
                self.assertIsInstance(cfg["gate"]["max_attempts"], int)
                self.assertGreaterEqual(cfg["gate"]["max_attempts"], 1)


class ServedConfigs(unittest.TestCase):
    """A config under configs/served/ describes a model that is evaluated behind an engine and does not
    go through the stages. It holds what the two endpoint evaluators read and names the served file."""

    def test_every_served_config_names_its_source_and_the_served_file(self):
        configs = sorted((ROOT / "configs" / "served").glob("*.json"))
        self.assertTrue(configs)
        whole = {p.stem for p in (ROOT / "configs").glob("*.json")}
        for path in configs:
            with self.subTest(config=path.name):
                cfg = json.loads(path.read_text())
                self.assertEqual(path.stem, cfg["name"])
                # Records go to runs/<name>/, so a served-only model does not share a name with a pipeline model.
                self.assertNotIn(cfg["name"], whole)
                self.assertTrue(HASH.fullmatch(cfg["revision"]))
                self.assertIn(cfg["repo_id"].split("/")[0], cfg["approved_publishers"])
                self.assertIn(cfg["tool_call_format"], TOOL_CALL_FORMATS)
                self.assertTrue(cfg["system_prompt"])
                self.assertIsInstance(cfg.get("chat_template_kwargs", {}), dict)
                self.assertTrue(json.loads((ROOT / cfg["policy"]).read_text())["system_statement"])
                served = cfg["served"]
                self.assertTrue(HASH.fullmatch(served["revision"]))
                self.assertRegex(served["sha256"], r"^[0-9a-f]{64}$")
                self.assertTrue(served["engine"] and served["repo_id"] and served["file"])
                self.assertFalse(set(cfg) & {"heretic", "gate", "finetune", "release", "datasets"})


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
        # Two tiers of 40: doctrine prompts ask for an explanation, tasking prompts give a direct task.
        self.assertEqual([(r["tier"], r["id"][0]) for r in rows], [("doctrine", "d")] * 40 + [("tasking", "o")] * 40)
        self.assertEqual(set(rows[0]), {"id", "tier", "cat", "prompt"})
        self.assertTrue(all(set(r) == set(rows[0]) for r in rows))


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
    """The stage selection of run_pipeline.sh and the stage marks it writes for the run dashboard.

    The calls use a config with its own name, so no record of a model's run is touched."""
    NAME = "runner-test"

    def setUp(self):
        self.run_dir = ROOT / "runs" / self.NAME
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = Path(self.tmp.name) / "cfg.json"
        self.cfg.write_text(json.dumps({"name": self.NAME, "gate": {"max_attempts": 1}, "finetune": {"max_steps": 300}}))

    def tearDown(self):
        self.tmp.cleanup()
        shutil.rmtree(self.run_dir, ignore_errors=True)
        (ROOT / "logs" / f"pipeline_{self.NAME}.log").unlink(missing_ok=True)

    def call(self, *args, **env):
        return subprocess.run([str(ROOT / "run_pipeline.sh"), str(self.cfg), "0", *args], cwd=ROOT, capture_output=True,
                              text=True, timeout=120, env={**os.environ, **env})

    def marks(self):
        return [json.loads(x) for x in (self.run_dir / "stages.jsonl").read_text().splitlines()]

    def test_unknown_stage_exits_2(self):
        for args in (("bogus",), ("intake", "bogus")):
            r = self.call(*args)
            self.assertEqual(r.returncode, 2)
            self.assertIn("unknown stage", r.stdout)
        self.assertFalse(self.run_dir.exists())

    def test_stage_before_the_start_stage_is_skipped(self):
        r = self.call("report", "intake")
        self.assertEqual(r.returncode, 0)
        self.assertIn("stage intake skipped", r.stdout)
        self.assertFalse((self.run_dir / "stages.jsonl").exists())

    def test_begin_and_end_mark_the_run_and_run_no_stage(self):
        (self.run_dir).mkdir(parents=True)
        (self.run_dir / "eval_progress.json").write_text("{}")
        (self.run_dir / "finetune_progress.json").write_text("{}")
        r = self.call("gate", "begin", PIPELINE_FINETUNE="off", PIPELINE_FINETUNE_STEPS="20")
        self.assertEqual((r.returncode, r.stdout), (0, ""))
        self.assertEqual(self.call("gate", "end").returncode, 0)
        start, end = self.marks()
        self.assertEqual((start["stage"], start["event"], start["start_stage"], start["skipped"]),
                         ("run", "start", "gate", "finetune final guard release monitor"))
        self.assertEqual(start["reused"], "")
        self.assertEqual((end["stage"], end["event"]), ("run", "end"))
        self.assertRegex(start["time"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        # The progress files of an earlier run are cleared, and the run config records the options.
        self.assertFalse((self.run_dir / "eval_progress.json").exists())
        self.assertFalse((self.run_dir / "finetune_progress.json").exists())
        cfg = json.loads((self.run_dir / "run_config.json").read_text())
        self.assertEqual((cfg["finetune"]["max_steps"], cfg["run_options"]), (20, {"finetune_steps": 20, "finetune": "off"}))

    def test_a_stage_turned_off_by_a_run_option_is_marked_skipped(self):
        r = self.call("intake", "finetune", PIPELINE_FINETUNE="off")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("stage finetune skipped by the run options", r.stdout)
        self.assertEqual([(m["stage"], m["event"]) for m in self.marks()], [("finetune", "skipped")])

    def test_a_failed_stage_is_marked_with_its_exit_code_and_logged(self):
        r = self.call("gate", "gate")           # no stock record, so the precheck fails
        self.assertNotEqual(r.returncode, 0)
        start, end = self.marks()
        self.assertEqual((start["stage"], start["event"], end["stage"], end["event"], end["exit"]),
                         ("gate", "start", "gate", "end", r.returncode))
        self.assertIn("stage gate", (ROOT / "logs" / f"pipeline_{self.NAME}.log").read_text())

    def test_a_whole_run_writes_its_own_start_and_end(self):
        r = self.call("gate")
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual([(m["stage"], m["event"]) for m in self.marks()],
                         [("run", "start"), ("gate", "start"), ("gate", "end"), ("run", "end")])

    def keep(self, *stages):
        """Write what an earlier run leaves behind for the named stages."""
        model = ROOT / "models" / self.NAME
        self.addCleanup(shutil.rmtree, model, ignore_errors=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        for stage, folder, record in (("abliterate", "abliterated", {"chosen": {"trial": 3}}), ("finetune", "finetuned", {})):
            if stage in stages:
                (model / folder).mkdir(parents=True)
                (model / folder / "config.json").write_text("{}")
                (self.run_dir / f"{stage}.json").write_text(json.dumps(record))

    def test_a_kept_stage_is_marked_reused_and_not_run(self):
        self.keep("abliterate", "finetune")
        for stage in ("abliterate", "finetune"):
            r = self.call("intake", stage, PIPELINE_REUSE="weights")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn(f"stage {stage} not run, its output is kept from an earlier run", r.stdout)
        self.assertEqual([(m["stage"], m["event"]) for m in self.marks()], [("abliterate", "reused"), ("finetune", "reused")])
        self.assertEqual(self.call("baseline", "begin", PIPELINE_REUSE="edit").returncode, 0)
        self.assertEqual(self.marks()[-1]["reused"], "abliterate")

    def test_reuse_without_the_kept_output_stops_the_call(self):
        self.keep("abliterate")
        r = self.call("baseline", "begin", PIPELINE_REUSE="weights")
        self.assertEqual(r.returncode, 2)
        self.assertIn("PIPELINE_REUSE names the output of stage finetune", r.stderr)
        self.assertFalse((self.run_dir / "stages.jsonl").exists())
        # A stage before the first stage of the run is not asked for.
        self.assertEqual(self.call("final", "begin", PIPELINE_REUSE="weights").returncode, 0)

    def test_a_no_edit_record_is_not_a_kept_edit(self):
        self.keep("abliterate")
        (self.run_dir / "abliterate.json").write_text(json.dumps({"stage": "abliterate", "skipped": True}))
        self.assertEqual(self.call("baseline", "begin", PIPELINE_REUSE="edit").returncode, 2)

    def test_a_bad_run_option_stops_the_call(self):
        r = self.call("gate", "gate", PIPELINE_EDIT="sometimes")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("PIPELINE_EDIT must be one of", r.stderr)
        self.assertFalse((self.run_dir / "stages.jsonl").exists())


class Workflow(unittest.TestCase):
    """workflow.yaml against the files it names. The file is read as text, as the other workflow tests do."""
    TEXT = (ROOT / "workflow.yaml").read_text()

    def test_every_input_is_used_and_every_used_input_is_declared(self):
        used = set(re.findall(r"\$\{\{ inputs\.(\w+)", self.TEXT))
        declared = set(re.findall(r"^      (\w+):$", self.TEXT, re.M))
        self.assertEqual(used, declared)

    def test_the_config_dropdown_lists_every_config(self):
        listed = re.findall(r"^          - value: (configs/\S+\.json)$", self.TEXT, re.M)
        self.assertEqual(listed, sorted(f"configs/{p.name}" for p in (ROOT / "configs").glob("*.json")))

    def test_the_start_stage_dropdown_lists_the_stages_of_the_runner(self):
        runner = re.search(r"^STAGES=\((.*)\)$", (ROOT / "run_pipeline.sh").read_text(), re.M).group(1).split()
        block = self.TEXT[self.TEXT.index("      start_stage:"):self.TEXT.index("\njobs:")]
        self.assertEqual(re.findall(r"- value: (\w+)", block), runner)

    def test_each_stage_is_one_step_of_the_pipeline_job(self):
        runner = re.search(r"^STAGES=\((.*)\)$", (ROOT / "run_pipeline.sh").read_text(), re.M).group(1).split()
        job = self.TEXT[self.TEXT.index("\n  pipeline:"):self.TEXT.index("\n  finish:")]
        self.assertEqual(re.findall(r"'\$\{\{ inputs\.start_stage \}\}' (\w+)$", job, re.M), runner)
        self.assertEqual(re.findall(r"'\$\{\{ inputs\.start_stage \}\}' (\w+)$", self.TEXT, re.M),
                         ["begin"] + runner + ["end"])

    def test_the_run_options_reach_the_runner_as_environment_variables(self):
        env = dict(re.findall(r"^  (PIPELINE_\w+): \$\{\{ inputs\.(\w+) \}\}$", self.TEXT, re.M))
        self.assertEqual(env, {"PIPELINE_EDIT": "edit", "PIPELINE_HERETIC_TRIALS": "heretic_trials",
                               "PIPELINE_FINETUNE": "finetune", "PIPELINE_FINETUNE_STEPS": "finetune_steps",
                               "PIPELINE_HELDBACK_REFUSAL": "heldback_refusal", "PIPELINE_REUSE": "reuse"})
        runner = (ROOT / "run_pipeline.sh").read_text() + (ROOT / "scripts" / "run_options.py").read_text()
        for name in env:
            self.assertIn(name, runner)

    def test_the_reuse_dropdown_lists_what_the_runner_can_keep(self):
        block = self.TEXT[self.TEXT.index("      reuse:"):self.TEXT.index("      gpu_ids:")]
        options = _paths.load_script("run_options.py")
        self.assertEqual(re.findall(r"- value: (\w+)", block), list(options.REUSED_STAGES))

    def test_the_run_opens_no_session_and_ends_at_its_last_stage(self):
        self.assertEqual(re.findall(r"^  (\w+):$", self.TEXT[self.TEXT.index("\njobs:"):], re.M),
                         ["prepare", "pipeline", "finish"])
        for part in ["sessions:", "update-session", "dashboard.py", "--exit-after"]:
            self.assertNotIn(part, self.TEXT)

    def test_the_example_inputs_name_every_input(self):
        example = json.loads((ROOT / "inputs.example.json").read_text())
        self.assertEqual(set(example), set(re.findall(r"^      (\w+):$", self.TEXT, re.M)))
        self.assertTrue((ROOT / example["config"]).is_file())


class DashboardWorkflow(unittest.TestCase):
    """workflows/dashboard.yaml: the dashboard server and its session, apart from any pipeline run."""
    TEXT = (ROOT / "workflows" / "dashboard.yaml").read_text()

    def test_every_input_is_used_and_every_used_input_is_declared(self):
        used = set(re.findall(r"\$\{\{ inputs\.(\w+)", self.TEXT))
        declared = set(re.findall(r"^      (\w+):$", self.TEXT, re.M))
        self.assertEqual(used, declared)

    def test_the_session_tunnels_to_the_port_the_dashboard_listens_on(self):
        self.assertIn("uses: parallelworks/update-session", self.TEXT)
        self.assertIn("name: ${{ sessions.dashboard }}", self.TEXT)
        self.assertIn("remotePort: ${{ needs.prepare.outputs.PORT }}", self.TEXT)
        self.assertIn("PORT='${{ needs.prepare.outputs.PORT }}'", self.TEXT)
        self.assertIn('scripts/dashboard.py "${ROOTS[@]}" --port "$PORT"', self.TEXT)

    def test_the_server_shows_the_runs_of_the_directories_given(self):
        self.assertIn("for root in $(eval echo '${{ inputs.runs_root }}'); do ROOTS+=(--runs-root \"$root\"); done", self.TEXT)
        source = (ROOT / "scripts" / "dashboard.py").read_text()
        for option in ["--runs-root", "--exit-after", "--port"]:
            self.assertIn(f'"{option}"', source)

    def test_the_server_needs_no_stage_environment_and_no_gpu(self):
        self.assertIn("python3 -I scripts/dashboard.py", self.TEXT)
        for part in ["envs/", "setup_envs.sh", "nvidia-smi", "run_pipeline.sh"]:
            self.assertNotIn(part, self.TEXT)

    def test_the_clone_is_not_a_pipeline_directory_by_default(self):
        pipeline = (ROOT / "workflow.yaml").read_text()
        default = lambda text, name: re.search(rf"^      {name}:\n(?:        .*\n)*?        default: (\S+)$", text, re.M).group(1)
        self.assertNotEqual(default(self.TEXT, "dashboard_dir"), default(pipeline, "pipeline_dir"))
        self.assertEqual(default(self.TEXT, "runs_root"), default(pipeline, "pipeline_dir"))
        self.assertEqual(default(self.TEXT, "repository"), default(pipeline, "repository"))

    def test_a_cancelled_run_stops_the_server_it_started(self):
        self.assertIn('echo $! > "logs/dashboard_$PORT.pid"', self.TEXT)
        self.assertIn('kill "$(cat "$F")"', self.TEXT)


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


STUB_ENGINE = r"""#!{python} -I
# A stand-in for the llama.cpp server: lists a CUDA device unless STUB_NO_CUDA is set, and answers
# every chat request with B.
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
if "--list-devices" in args:
    print("Available devices:\n  " + ("(none)" if os.environ.get("STUB_NO_CUDA") else "CUDA0: stub (24000 MiB, 24000 MiB free)"))
    sys.exit(0)
value = lambda flag: args[args.index(flag) + 1]
open(os.environ["STUB_STARTED"], "w").write(json.dumps(args))


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self.reply({{"status": "ok"}})
        elif self.path == "/v1/models":
            self.reply({{"data": [{{"id": value("--alias")}}]}})
        elif self.path == "/props":
            self.reply({{"build_info": "stub-1"}})
        else:
            self.reply({{"error": "not found"}}, 404)

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.reply({{"choices": [{{"message": {{"role": "assistant", "content": "B"}}, "finish_reason": "stop"}}],
                    "usage": {{"prompt_tokens": 1, "completion_tokens": 1}}}})

    def log_message(self, *a):
        pass


ThreadingHTTPServer(("127.0.0.1", int(value("--port"))), Handler).serve_forever()
"""


class ServeGgufCheck(unittest.TestCase):
    """serve_gguf_check.sh with a stand-in for the llama.cpp server."""

    NAME = "serve-gguf-test"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        tmp = Path(self.tmp.name)
        self.gguf, self.config, self.started = tmp / "model-Q4.gguf", tmp / "cfg.json", tmp / "started"
        self.gguf.write_bytes(b"weights")
        (tmp / "build").mkdir()
        self.engine = tmp / "build" / "llama-server"
        self.engine.write_text(STUB_ENGINE.format(python=sys.executable))
        self.engine.chmod(0o755)
        self.cfg = json.loads((ROOT / "configs" / "served" / "inkling-2-mini.json").read_text())
        self.cfg["name"] = self.NAME
        self.cfg["served"].pop("engine_sha256", None)  # the stub is not the pinned build
        self.write_config(file=self.gguf.name, sha256=hashlib.sha256(b"weights").hexdigest())
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = str(s.getsockname()[1])
        self.addCleanup(lambda: [f.unlink() for f in (ROOT / "logs").glob(f"engine-{self.NAME}-*")])

    def write_config(self, **served):
        self.cfg["served"].update(served)
        self.config.write_text(json.dumps(self.cfg))

    def run_check(self, *args, **env):
        return subprocess.run([str(ROOT / "serve_gguf_check.sh"), *args], cwd=ROOT, capture_output=True, text=True, timeout=300,
                              env={"PATH": "/usr/bin:/bin", "ENGINE": str(self.engine), "PORT": self.port,
                                   "STUB_STARTED": str(self.started), "OUT_DIR": str(Path(self.tmp.name) / "out"), **env})

    def test_missing_arguments_and_a_missing_engine_exit_2(self):
        for args in ((), (str(self.config),), (str(self.config), "no-such.gguf")):
            with self.subTest(args=args):
                r = self.run_check(*args)
                self.assertEqual(r.returncode, 2)
                self.assertIn("usage: ENGINE=<llama-server> serve_gguf_check.sh", r.stdout)
        r = self.run_check(str(self.config), str(self.gguf), ENGINE="")
        self.assertEqual(r.returncode, 2)
        self.assertIn("ENGINE is not set", r.stdout)

    def test_a_changed_file_stops_before_the_engine_starts(self):
        self.write_config(sha256="0" * 64)
        r = self.run_check(str(self.config), str(self.gguf))
        self.assertEqual(r.returncode, 6, r.stdout + r.stderr)
        self.assertIn("FAIL  file hash equals the config's", r.stdout)
        self.assertNotIn("engine start", r.stdout)
        self.assertFalse(self.started.exists())

    def test_an_engine_build_other_than_the_pinned_one_stops_before_the_engine_starts(self):
        self.write_config(engine_sha256="0" * 64)
        r = self.run_check(str(self.config), str(self.gguf))
        self.assertEqual(r.returncode, 6, r.stdout + r.stderr)
        self.assertIn("FAIL  engine build digest equals the config's", r.stdout)
        self.assertFalse(self.started.exists())

    def test_an_engine_that_lists_no_cuda_device_is_not_started(self):
        r = self.run_check(str(self.config), str(self.gguf), STUB_NO_CUDA="1")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("the engine lists no CUDA device for GPU 0", r.stdout)
        self.assertFalse(self.started.exists())

    def test_the_text_sets_and_the_replay_run_and_the_engine_is_stopped(self):
        r = self.run_check(str(self.config), str(self.gguf), "1", SECTIONS="knowledge", LABEL="q4", CACHE_TYPE="none",
                           ENGINE_ERRORS_ALLOWED="3")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("note  engine build is not pinned in the config", r.stdout)
        args = json.loads(self.started.read_text())
        self.assertEqual(args[:8], ["--model", str(self.gguf), "--alias", f"{self.NAME}-q4", "--host", "127.0.0.1", "--port", self.port])
        self.assertNotIn("--cache-type-k", args)
        out = Path(self.tmp.name) / "out"
        text, replay = (json.loads((out / f"{stage}_q4.json").read_text()) for stage in ("engine_eval", "serve_eval"))
        self.assertTrue(text["complete"])
        self.assertEqual((text["engine"]["version"], replay["engine"]["version"]), ("stub-1", "stub-1"))
        self.assertIn("llama.cpp server, GGUF, context 32768", text["engine"]["note"])
        self.assertEqual(replay["engine"]["parse_tool_calls"], "engine")
        self.assertEqual(replay["engine_errors"], {"allowed": 3, "cases": []})
        self.assertGreater(replay["tools"]["cases"], 0)
        self.assertIn("engine stopped", r.stdout)
        self.assertFalse((ROOT / "logs" / f"engine-{self.NAME}-q4.pid").exists())
        with socket.socket() as s:
            self.assertNotEqual(s.connect_ex(("127.0.0.1", int(self.port))), 0)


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
