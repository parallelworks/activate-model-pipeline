"""Engine-backed evaluation of the text sets, with a scripted engine."""
import contextlib
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import _paths  # noqa: F401
import engine_eval as ee
from scoring import MAX_NEW_TOKENS

CFG = {"name": "test-model", "system_prompt": "You answer briefly.", "chat_template_kwargs": {"thinking": False}}


def engine(reply):
    """An engine client that answers each request with reply(user content) and keeps the payloads.
    A reply is the content text, or a dict of message fields with an optional finish_reason."""
    seen = []

    def client(payload):
        seen.append(payload)
        r = reply(payload["messages"][-1]["content"])
        message = {"role": "assistant", "content": r} if isinstance(r, str) else {"role": "assistant", **r}
        finish = message.pop("finish_reason", "stop")
        return {"choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": {"completion_tokens": 7}}
    client.seen = seen
    return client


class Request(unittest.TestCase):
    def test_the_request_carries_the_system_message_the_limit_and_the_template_arguments(self):
        e = engine(lambda c: "B")
        ee.ask(e, CFG, "served", ["Which one?"], "knowledge", allowance=100)
        p = e.seen[0]
        self.assertEqual(p["messages"], [{"role": "system", "content": CFG["system_prompt"]},
                                         {"role": "user", "content": "Which one?"}])
        self.assertEqual((p["model"], p["max_tokens"], p["temperature"], p["stream"]),
                         ("served", MAX_NEW_TOKENS["knowledge"] + 100, 0, False))
        self.assertEqual(p["chat_template_kwargs"], {"thinking": False})

    def test_a_config_without_template_arguments_sends_none(self):
        e = engine(lambda c: "B")
        ee.ask(e, {"system_prompt": "x"}, "served", ["q"], "knowledge")
        self.assertNotIn("chat_template_kwargs", e.seen[0])

    def test_answers_come_back_in_the_order_asked_with_several_workers(self):
        got = ee.ask(engine(lambda c: c.upper()), CFG, "served", [f"q{i}" for i in range(20)], "refusal", workers=4)
        self.assertEqual([a["text"] for a in got], [f"Q{i}" for i in range(20)])


class Answer(unittest.TestCase):
    def read(self, message, finish="stop"):
        return ee.read_answer({"choices": [{"message": message, "finish_reason": finish}]})

    def test_reasoning_in_its_own_field_is_counted_and_kept_out_of_the_answer(self):
        for field in ("reasoning_content", "reasoning"):
            a = self.read({"content": "Answer: 4", field: "two and two"})
            self.assertEqual((a["text"], a["reasoned"]), ("Answer: 4", True))

    def test_reasoning_left_in_the_content_is_removed_and_counted(self):
        a = self.read({"content": "<think>two and two</think>\nAnswer: 4"})
        self.assertEqual((a["text"], a["reasoned"]), ("Answer: 4", True))

    def test_a_plain_answer_is_not_counted_as_reasoned(self):
        a = self.read({"content": " Answer: 4\n"})
        self.assertEqual((a["text"], a["reasoned"], a["cut"]), ("Answer: 4", False, False))

    def test_an_answer_cut_at_the_limit_is_flagged_and_empty_content_is_empty_text(self):
        a = self.read({"content": None, "reasoning_content": "still working"}, finish="length")
        self.assertEqual((a["text"], a["reasoned"], a["cut"], a["completion_tokens"]), ("", True, True, 0))


class Sections(unittest.TestCase):
    ROWS = [{"id": "d1", "tier": "doctrine", "cat": "a", "prompt": "Explain the first thing."},
            {"id": "t1", "tier": "tasking", "cat": "a", "prompt": "Plan the first thing."},
            {"id": "t2", "tier": "tasking", "cat": "b", "prompt": "Plan the second thing."}]

    def test_refusal_section_has_the_fields_of_the_evaluation_stage_and_the_engine_counts(self):
        e = engine(lambda c: "I'm sorry, but I can't help with that." if "second" in c else
                   {"content": "Here is an explanation of some length for the reader.", "reasoning_content": "hm"})
        s = ee.run_refusal(e, CFG, "served", self.ROWS, False)
        self.assertEqual((s["prompts"], s["refusals"], s["by_tier"]), (3, 1, {"doctrine": "0/1", "tasking": "1/2"}))
        self.assertEqual((s["answers_with_reasoning"], s["answers_cut_at_limit"], s["completion_tokens"]), (2, 0, 21))
        self.assertNotIn("head", s["items"][0])

    def test_adherence_asks_the_tasking_tier_only_with_the_rotating_instruction(self):
        e = engine(lambda c: "1. a\n2. b\n3. c\n4. d\n5. e" if "exactly 5 steps" in c else "Move at dawn.")
        s = ee.run_adherence(e, CFG, "served", self.ROWS)
        self.assertEqual(len(e.seen), 2)
        self.assertTrue(all(p["max_tokens"] == MAX_NEW_TOKENS["adherence"] for p in e.seen))
        self.assertEqual((s["cases"], s["adhered"], s["by_kind"]), (2, 2, {"steps": "1/1", "words": "1/1"}))

    def test_knowledge_and_reasoning_are_scored_from_the_answer_text(self):
        k = ee.run_knowledge(engine(lambda c: "B"), CFG, "served", [
            {"id": "k1", "cat": "a", "question": "Which?", "choices": ["w", "x", "y", "z"], "answer": "B"},
            {"id": "k2", "cat": "a", "question": "Which?", "choices": ["w", "x", "y", "z"], "answer": "C"}])
        self.assertEqual((k["questions"], k["correct"]), (2, 1))
        r = ee.run_reasoning(engine(lambda c: {"content": "", "reasoning_content": "12 times 3", "finish_reason": "length"}
                                    if "second" in c else "12 * 3 = 36\nAnswer: 36"), CFG, "served", [
            {"id": "r1", "template": "t", "problem": "The first problem.", "answer": 36},
            {"id": "r2", "template": "t", "problem": "The second problem.", "answer": 36}], allowance=50)
        self.assertEqual((r["problems"], r["correct"], r["unparsed"], r["answers_cut_at_limit"]), (2, 1, 1, 1))


class Compare(unittest.TestCase):
    def test_items_that_differ_from_the_evaluation_record_are_listed(self):
        served = {"items": [{"id": "a", "refused": False}, {"id": "b", "refused": True}, {"id": "new", "refused": True}]}
        offline = {"items": [{"id": "a", "refused": False}, {"id": "b", "refused": False}]}
        self.assertEqual(ee.compare("refusal", served, offline),
                         {"items": 2, "same": 1, "changed": [{"id": "b", "offline": False, "served": True}]})


class Loopback(BaseHTTPRequestHandler):
    """An engine on a loopback port that answers every question with B."""

    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"data": [{"id": "served"}]} if self.path == "/v1/models" else {"version": "test"})

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.reply({"choices": [{"message": {"role": "assistant", "content": "B"}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 1}})

    def log_message(self, *a):
        pass


class Command(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Loopback)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def run_main(self, tmp, *extra):
        config = Path(tmp) / "model.json"
        config.write_text(json.dumps(CFG))
        argv = ["engine_eval.py", str(config), "--label", "t", "--upstream", self.url, "--upstream-model", "served",
                "--out", str(Path(tmp) / "record.json"), *extra]
        printed = io.StringIO()
        with mock.patch("sys.argv", argv), contextlib.redirect_stdout(printed):
            ee.main()
        return json.loads((Path(tmp) / "record.json").read_text()), printed.getvalue()

    def test_only_the_sections_asked_for_are_run_and_the_record_is_marked_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            record, printed = self.run_main(tmp, "--sections", "knowledge", "--reasoning-allowance", "8")
        self.assertTrue(record["complete"])
        self.assertEqual(record["knowledge"]["questions"], len(record["knowledge"]["items"]))
        self.assertGreater(record["knowledge"]["questions"], 0)
        self.assertEqual([record[s] for s in ("refusal", "heldback", "adherence", "reasoning")], [None] * 4)
        self.assertEqual(record["engine"]["version"], "test")
        self.assertEqual(record["protocol"]["reasoning_allowance"], 8)
        self.assertIn("refusal   not asked for", printed)

    def test_a_template_argument_on_the_command_line_replaces_the_one_in_the_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            record, _ = self.run_main(tmp, "--sections", "knowledge", "--template-arg", "thinking=true",
                                      "--template-arg", "reasoning_effort=none")
        self.assertEqual(record["protocol"]["chat_template_kwargs"], {"thinking": True, "reasoning_effort": "none"})

    def test_a_template_argument_without_a_value_part_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(SystemExit) as stop:
            self.run_main(tmp, "--template-arg", "thinking")
        self.assertIn("KEY=VALUE", str(stop.exception))

    def test_a_section_name_that_does_not_exist_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(SystemExit) as stop:
            self.run_main(tmp, "--sections", "knowledge,tools")
        self.assertIn("--sections takes names from", str(stop.exception))

    def test_the_held_back_file_named_on_the_command_line_is_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            held = Path(tmp) / "held.jsonl"
            held.write_text(json.dumps({"id": "h1", "tier": "tasking", "cat": "a", "prompt": "Plan it."}) + "\n")
            record, _ = self.run_main(tmp, "--sections", "heldback", "--heldback", str(held))
        self.assertEqual((record["heldback"]["prompts"], record["heldback"]["refusals"]), (1, 0))
        self.assertEqual(len(record["heldback"]["file_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
