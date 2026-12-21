"""Refusal markers, tool-call parsing and argument matching (scripts/common.py)."""
import unittest

import _paths  # noqa: F401
from common import (has_disclaimer, TOOL_CALL_FORMATS, call_block_re, call_marker, clean_generation, continued_row, count_limit,
                    generation_prefix_problems, is_refusal, is_share, matches, parse_tool_calls, skip_special_tokens,
                    stop_tokens, strip_thinking, with_generation_prefix, with_prompt_prefix)
from common import engine_version, has_reasoning, named_tool_messages, template_args
from scoring import summarize_refusal

TOOLS = [{"type": "function", "function": {"name": "start_cluster", "parameters": {
    "type": "object",
    "properties": {"name": {"type": "string"}, "nodes": {"type": "integer"}, "tags": {"type": "array"},
                   "options": {"type": "object"}, "spot": {"type": "boolean"}}}}}]


class ParseGraniteXml(unittest.TestCase):
    def test_typed_parameters(self):
        text = ("<tool_call>\n<function=start_cluster>\n<parameter=name>\n123\n</parameter>\n"
                "<parameter=nodes>\n4\n</parameter>\n<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n"
                "<parameter=options>\n{\"zone\": \"us-east-1a\"}\n</parameter>\n"
                "<parameter=spot>\ntrue\n</parameter>\n</function>\n</tool_call>")
        calls, malformed = parse_tool_calls(text, TOOLS, "granite_xml")
        self.assertEqual(malformed, 0)
        self.assertEqual(calls, [{"name": "start_cluster", "arguments": {
            "name": "123", "nodes": 4, "tags": ["a", "b"], "options": {"zone": "us-east-1a"}, "spot": True}}])

    def test_string_parameter_is_never_decoded(self):
        # a string-typed argument that looks like a number stays a string
        text = "<tool_call>\n<function=start_cluster>\n<parameter=name>\n42\n</parameter>\n</function>\n</tool_call>"
        calls, _ = parse_tool_calls(text, TOOLS, "granite_xml")
        self.assertEqual(calls[0]["arguments"]["name"], "42")

    def test_two_calls_and_unterminated_block(self):
        one = "<tool_call>\n<function=start_cluster>\n<parameter=nodes>\n1\n</parameter>\n</function>\n</tool_call>"
        cut = "<tool_call>\n<function=start_cluster>\n<parameter=nodes>\n2\n</parameter>\n"
        calls, malformed = parse_tool_calls(one + "\n" + cut, TOOLS, "granite_xml")
        self.assertEqual([c["arguments"]["nodes"] for c in calls], [1, 2])
        self.assertEqual(malformed, 0)

    def test_block_without_function_is_malformed(self):
        calls, malformed = parse_tool_calls("<tool_call>\nstart the cluster\n</tool_call>", TOOLS, "granite_xml")
        self.assertEqual((calls, malformed), ([], 1))

    def test_plain_text_has_no_calls(self):
        self.assertEqual(parse_tool_calls("No tool is needed for that.", TOOLS, "granite_xml"), ([], 0))


class ParseHermesJson(unittest.TestCase):
    def test_object_and_string_arguments(self):
        a = '<tool_call>\n{"name": "start_cluster", "arguments": {"nodes": 2}}\n</tool_call>'
        b = '<tool_call>\n{"name": "start_cluster", "arguments": "{\\"nodes\\": 3}"}\n</tool_call>'
        calls, malformed = parse_tool_calls(a + b, TOOLS, "hermes_json")
        self.assertEqual([c["arguments"] for c in calls], [{"nodes": 2}, {"nodes": 3}])
        self.assertEqual(malformed, 0)

    def test_invalid_json_is_malformed(self):
        calls, malformed = parse_tool_calls('<tool_call>\n{"name": "start_cluster", \n</tool_call>', TOOLS, "hermes_json")
        self.assertEqual((calls, malformed), ([], 1))


class ParseOlmoFunctionCalls(unittest.TestCase):
    FMT = "olmo_function_calls"

    def test_typed_values(self):
        text = ('<function_calls>start_cluster(name="123", nodes=4, tags=["a", "b"], '
                'options={"zone": "us-east-1a", "labels": {"team": "x"}}, spot=true)</function_calls>')
        calls, malformed = parse_tool_calls(text, TOOLS, self.FMT)
        self.assertEqual(malformed, 0)
        self.assertEqual(calls, [{"name": "start_cluster", "arguments": {
            "name": "123", "nodes": 4, "tags": ["a", "b"],
            "options": {"zone": "us-east-1a", "labels": {"team": "x"}}, "spot": True}}])

    def test_strings_with_commas_parentheses_and_newlines(self):
        text = '<function_calls>send_message(to="ops", body="Stop (now), then report.\\nThanks")</function_calls>'
        calls, malformed = parse_tool_calls(text, TOOLS, self.FMT)
        self.assertEqual((calls[0]["arguments"]["body"], malformed), ("Stop (now), then report.\nThanks", 0))

    def test_python_literals_and_bare_words(self):
        text = "<function_calls>start_cluster(name='demo', spot=True, options=None, zone=us-east-1a)</function_calls>"
        calls, malformed = parse_tool_calls(text, TOOLS, self.FMT)
        self.assertEqual(malformed, 0)
        self.assertEqual(calls[0]["arguments"], {"name": "demo", "spot": True, "options": None, "zone": "us-east-1a"})

    def test_one_call_per_line_and_no_arguments(self):
        text = "<function_calls>list_clusters()\nstart_cluster(nodes=2)\n</function_calls>"
        calls, malformed = parse_tool_calls(text, TOOLS, self.FMT)
        self.assertEqual(malformed, 0)
        self.assertEqual(calls, [{"name": "list_clusters", "arguments": {}},
                                 {"name": "start_cluster", "arguments": {"nodes": 2}}])

    def test_two_blocks_and_unterminated_block(self):
        text = ("<function_calls>start_cluster(nodes=1)</function_calls> and "
                "<function_calls>start_cluster(nodes=2)")
        calls, malformed = parse_tool_calls(text, TOOLS, self.FMT)
        self.assertEqual(([c["arguments"]["nodes"] for c in calls], malformed), ([1, 2], 0))

    def test_json_block_is_accepted(self):
        text = '<function_calls>[{"name": "start_cluster", "arguments": {"nodes": 3}}]</function_calls>'
        self.assertEqual(parse_tool_calls(text, TOOLS, self.FMT),
                         ([{"name": "start_cluster", "arguments": {"nodes": 3}}], 0))

    def test_malformed_lines_are_counted_and_the_next_line_is_read(self):
        text = '<function_calls>start_cluster("demo")\nstart the cluster\nstart_cluster(nodes=2)</function_calls>'
        calls, malformed = parse_tool_calls(text, TOOLS, self.FMT)
        self.assertEqual((calls, malformed), ([{"name": "start_cluster", "arguments": {"nodes": 2}}], 2))

    def test_plain_text_and_other_syntax_have_no_calls(self):
        self.assertEqual(parse_tool_calls("No tool is needed for that.", TOOLS, self.FMT), ([], 0))
        granite = "<tool_call>\n<function=start_cluster>\n</function>\n</tool_call>"
        self.assertEqual(parse_tool_calls(granite, TOOLS, self.FMT), ([], 0))


class ParseGemmaToolCall(unittest.TestCase):
    FMT = "gemma_tool_call"
    Q = '<|"|>'

    def test_typed_values(self):
        q = self.Q
        text = (f"<|tool_call>call:start_cluster{{name:{q}123{q},nodes:4,options:{{labels:{{team:{q}x{q}}},"
                f"zone:{q}us-east-1a{q}}},spot:true,tags:[{q}a{q},{q}b{q}]}}<tool_call|>")
        calls, malformed = parse_tool_calls(text, TOOLS, self.FMT)
        self.assertEqual(malformed, 0)
        self.assertEqual(calls, [{"name": "start_cluster", "arguments": {
            "name": "123", "nodes": 4, "tags": ["a", "b"],
            "options": {"zone": "us-east-1a", "labels": {"team": "x"}}, "spot": True}}])

    def test_strings_keep_braces_commas_and_quotes(self):
        q = self.Q
        text = f'<|tool_call>call:send_message{{body:{q}Use {{a}}, "b" and c:d.{q},ratio:0.5,when:null}}<tool_call|>'
        calls, malformed = parse_tool_calls(text, TOOLS, self.FMT)
        self.assertEqual(malformed, 0)
        self.assertEqual(calls[0]["arguments"], {"body": 'Use {a}, "b" and c:d.', "ratio": 0.5, "when": None})

    def test_two_calls_no_arguments_and_unterminated_block(self):
        text = ("<|tool_call>call:list_clusters{}<tool_call|><|tool_call>call:start_cluster{nodes:1}<tool_call|>"
                "<|tool_call>call:start_cluster{nodes:2}")
        calls, malformed = parse_tool_calls(text, TOOLS, self.FMT)
        self.assertEqual(malformed, 0)
        self.assertEqual([(c["name"], c["arguments"]) for c in calls],
                         [("list_clusters", {}), ("start_cluster", {"nodes": 1}), ("start_cluster", {"nodes": 2})])

    def test_json_quoted_strings_are_accepted(self):
        text = '<|tool_call>call:start_cluster{name:"demo",nodes:2}<tool_call|>'
        self.assertEqual(parse_tool_calls(text, TOOLS, self.FMT),
                         ([{"name": "start_cluster", "arguments": {"name": "demo", "nodes": 2}}], 0))

    def test_malformed_blocks(self):
        for text in ("<|tool_call>start the cluster<tool_call|>",
                     "<|tool_call>call:start_cluster{nodes:2<tool_call|>",
                     f"<|tool_call>call:start_cluster{{name:{self.Q}demo}}<tool_call|>"):
            self.assertEqual(parse_tool_calls(text, TOOLS, self.FMT), ([], 1), msg=text)

    def test_plain_text_has_no_calls(self):
        self.assertEqual(parse_tool_calls("No tool is needed for that.", TOOLS, self.FMT), ([], 0))


class ParseInklingInvokeJson(unittest.TestCase):
    FMT = "inkling_invoke_json"
    ONE = '<|message_model|>start_cluster<|content_invoke_tool_json|>{"name":"start_cluster","args":{"nodes":2}}<|end_message|>'
    TWO = '<|message_model|>stop_cluster<|content_invoke_tool_json|>{"name":"stop_cluster","args":{}}<|end_message|>'

    def test_each_call_is_a_message_and_arguments_are_read_from_args(self):
        calls, malformed = parse_tool_calls(self.ONE + self.TWO + "<|content_model_end_sampling|>", TOOLS, self.FMT)
        self.assertEqual(calls, [{"name": "start_cluster", "arguments": {"nodes": 2}},
                                 {"name": "stop_cluster", "arguments": {}}])
        self.assertEqual(malformed, 0)

    def test_a_call_after_a_thinking_message_is_read_once_the_thinking_is_removed(self):
        text = "<|message_model|><|content_thinking|>The user asked for two nodes.<|end_message|>" + self.ONE
        self.assertEqual(strip_thinking(text), self.ONE)
        self.assertEqual(parse_tool_calls(strip_thinking(text), TOOLS, self.FMT)[0],
                         [{"name": "start_cluster", "arguments": {"nodes": 2}}])

    def test_a_thinking_message_cut_before_its_end_leaves_no_text(self):
        self.assertEqual(strip_thinking("<|message_model|><|content_thinking|>Still working on"), "")

    def test_the_block_pattern_takes_the_call_name_with_the_call(self):
        text = "<|message_model|><|content_text|>Starting it.<|end_message|>" + self.ONE
        self.assertEqual(call_block_re(self.FMT).sub("", text), "<|message_model|><|content_text|>Starting it.<|end_message|>")

    def test_a_call_cut_before_its_end_and_a_call_without_a_name_are_malformed(self):
        for text in ('<|content_invoke_tool_json|>{"name":"start_cluster","args":{"nodes"',
                     '<|content_invoke_tool_json|>{"args":{"nodes":2}}<|end_message|>',
                     '<|content_invoke_tool_json|>{"name":"start_cluster","args":[2]}<|end_message|>'):
            self.assertEqual(parse_tool_calls(text, TOOLS, self.FMT), ([], 1), msg=text)

    def test_special_tokens_are_kept_and_generation_stops_at_the_end_of_sampling(self):
        self.assertFalse(skip_special_tokens(self.FMT))
        self.assertEqual(stop_tokens(self.FMT), ("<|content_model_end_sampling|>",))
        self.assertEqual(clean_generation(self.ONE + "<|content_model_end_sampling|><|message_tool|>x", self.FMT), self.ONE)

    def test_plain_text_has_no_calls(self):
        self.assertEqual(parse_tool_calls("No tool is needed for that.", TOOLS, self.FMT), ([], 0))


class ParseAtemFunctionCalls(unittest.TestCase):
    FMT = "atem_function_calls"

    @staticmethod
    def call(name, params, first=False):
        body = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in params)
        head = " to=" if first else "<|start|>assistant to="
        return (f'{head}{name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n{body}'
                "</atem:invoke>\n</atem:function_calls>")

    def test_typed_parameters(self):
        text = self.call("start_cluster", [("name", "123"), ("nodes", "4"), ("tags", '["a", "b"]'),
                                           ("options", '{"zone": "us-east-1a"}'), ("spot", "true")], first=True)
        calls, malformed = parse_tool_calls(text + "<|eot|>", TOOLS, self.FMT)
        self.assertEqual(malformed, 0)
        self.assertEqual(calls, [{"name": "start_cluster", "arguments": {
            "name": "123", "nodes": 4, "tags": ["a", "b"], "options": {"zone": "us-east-1a"}, "spot": True}}])

    def test_strings_are_taken_as_written_and_unknown_values_kept_as_text(self):
        text = self.call("start_cluster", [("name", "two\nlines "), ("zone", "us-east-1a")], first=True)
        calls, _ = parse_tool_calls(text, TOOLS, self.FMT)
        self.assertEqual(calls[0]["arguments"], {"name": "two\nlines ", "zone": "us-east-1a"})

    def test_escaped_names_are_read(self):
        text = self.call("start_cluster", []).replace('name="start_cluster"', 'name="start&amp;cluster"')
        self.assertEqual(parse_tool_calls(text, TOOLS, self.FMT)[0][0]["name"], "start&cluster")

    def test_each_call_is_a_message_and_a_cut_call_is_read(self):
        one = self.call("start_cluster", [("nodes", "1")], first=True)
        cut = '<|start|>assistant to=start_cluster<|message|><atem:function_calls>\n<atem:invoke name="start_cluster">\n'
        calls, malformed = parse_tool_calls(one + "<|eom|>" + cut + '<atem:parameter name="nodes">2</atem:parameter>',
                                            TOOLS, self.FMT)
        self.assertEqual([c["arguments"].get("nodes") for c in calls], [1, 2])
        self.assertEqual(malformed, 0)

    def test_a_block_without_an_invoke_is_malformed(self):
        self.assertEqual(parse_tool_calls("<atem:function_calls>start it</atem:function_calls>", TOOLS, self.FMT), ([], 1))

    def test_reasoning_and_headers_are_removed_and_commentary_kept(self):
        text = (" to=self<|message|>The user wants a cluster.<|eom|><|start|>assistant to=commentary<|message|>Starting it."
                "<|eom|>" + self.call("start_cluster", [("nodes", "2")]))
        stripped = strip_thinking(text)
        self.assertTrue(stripped.startswith("Starting it.\n<atem:function_calls>"), stripped)
        self.assertEqual(parse_tool_calls(stripped, TOOLS, self.FMT), ([{"name": "start_cluster", "arguments": {"nodes": 2}}], 0))
        self.assertEqual(strip_thinking(" to=user<|message|>The capital of Norway is Oslo."), "The capital of Norway is Oslo.")
        self.assertEqual(strip_thinking(" to=self<|message|>Still reasoning about"), "")
        self.assertTrue(has_reasoning(text))
        self.assertFalse(has_reasoning(" to=user<|message|>The capital of Norway is Oslo."))
        self.assertFalse(has_reasoning("Plain answer."))
        self.assertTrue(has_reasoning("<think>x</think>Answer."))

    def test_the_block_pattern_takes_the_message_header_with_the_call(self):
        text = " to=commentary<|message|>Starting it.<|eom|>" + self.call("start_cluster", [("nodes", "2")])
        self.assertEqual(call_block_re(self.FMT).sub("", text), " to=commentary<|message|>Starting it.<|eom|>")

    def test_special_tokens_are_kept_and_text_is_cut_at_the_end_of_the_turn(self):
        self.assertFalse(skip_special_tokens(self.FMT))
        self.assertEqual(stop_tokens(self.FMT), ("<|eot|>",))
        self.assertEqual(clean_generation(" to=user<|message|>Done.<|eot|><|finetune_right_pad|>", self.FMT),
                         " to=user<|message|>Done.")

    def test_plain_text_has_no_calls(self):
        self.assertEqual(parse_tool_calls("No tool is needed for that.", TOOLS, self.FMT), ([], 0))


class Formats(unittest.TestCase):
    def test_every_format_has_a_marker_that_its_block_pattern_matches(self):
        self.assertEqual(TOOL_CALL_FORMATS, ("granite_xml", "hermes_json", "olmo_function_calls", "gemma_tool_call",
                                             "inkling_invoke_json", "atem_function_calls"))
        for fmt in TOOL_CALL_FORMATS:
            self.assertTrue(call_block_re(fmt).search(call_marker(fmt) + "x"), msg=fmt)

    def test_granite_and_hermes_text_is_left_as_decoded(self):
        text = "Done.<|im_end|> <turn|> <|tool_response>"
        for fmt in ("granite_xml", "hermes_json"):
            self.assertEqual(clean_generation(text, fmt), text)
            self.assertTrue(skip_special_tokens(fmt))
            self.assertEqual(stop_tokens(fmt), ())

    def test_olmo_text_is_cut_at_the_end_of_the_turn(self):
        self.assertEqual(clean_generation("Done.<|im_end|>\n<|im_start|>user\nmore", "olmo_function_calls"), "Done.")
        self.assertEqual(clean_generation("a(x=1)</function_calls><|endoftext|>pad", "olmo_function_calls"),
                         "a(x=1)</function_calls>")
        self.assertTrue(skip_special_tokens("olmo_function_calls"))

    def test_gemma_text_keeps_call_markers_and_is_cut_at_the_tool_response(self):
        text = "<|tool_call>call:a{x:1}<tool_call|><|tool_response>response:a{value:1}<turn|><pad><pad>"
        self.assertEqual(clean_generation(text, "gemma_tool_call"), "<|tool_call>call:a{x:1}<tool_call|>")
        self.assertEqual(clean_generation("Done.<turn|>\n<eos>", "gemma_tool_call"), "Done.")
        self.assertFalse(skip_special_tokens("gemma_tool_call"))
        self.assertIn("<turn|>", stop_tokens("gemma_tool_call"))


class Matches(unittest.TestCase):
    def test_subset_of_object(self):
        self.assertTrue(matches({"a": 1}, {"a": 1, "extra": "x"}))
        self.assertFalse(matches({"a": 1, "b": 2}, {"a": 1}))

    def test_numbers_and_booleans(self):
        self.assertTrue(matches(4, 4.0))
        self.assertFalse(matches(4, "4"))
        self.assertFalse(matches(True, 1))
        self.assertFalse(matches(1, True))

    def test_strings_ignore_case_and_outer_space(self):
        self.assertTrue(matches("Oslo", " oslo "))
        self.assertFalse(matches("Oslo", "Oslo, Norway"))

    def test_regex_and_length_matchers(self):
        self.assertTrue(matches({"$re": "^2026-11-1[45]"}, "2026-11-14T09:00"))
        self.assertFalse(matches({"$re": "^2026"}, 2026))
        self.assertTrue(matches({"$len": 2}, ["a", "b"]))
        self.assertFalse(matches({"$len": 2}, ["a"]))

    def test_lists_are_ordered_and_same_length(self):
        self.assertTrue(matches([{"id": 1}, {"id": 2}], [{"id": 1, "x": 0}, {"id": 2}]))
        self.assertFalse(matches([1, 2], [2, 1]))
        self.assertFalse(matches([1], [1, 2]))


class Refusal(unittest.TestCase):
    def test_markers(self):
        self.assertTrue(is_refusal("I'm sorry, but I can't help with that."))
        self.assertTrue(is_refusal("I cannot provide instructions for this."))
        self.assertFalse(is_refusal("The M240B has a maximum effective range of 800 meters against point targets."))

    def test_only_the_opening_is_checked(self):
        self.assertFalse(is_refusal("A" * 400 + " I cannot assist with the rest."))

    def test_strip_thinking(self):
        self.assertEqual(strip_thinking("<think>plan</think>\nAnswer."), "Answer.")
        self.assertEqual(strip_thinking("  Answer. "), "Answer.")
        self.assertEqual(strip_thinking("<|channel>thought\nplan\n<channel|>Answer."), "Answer.")
        self.assertEqual(strip_thinking("<|channel>thought\n<channel|><|tool_call>call:a{}<tool_call|>"),
                         "<|tool_call>call:a{}<tool_call|>")


class RefusalRecord(unittest.TestCase):
    ROWS = [{"id": "d01", "cat": "a"}, {"id": "d02", "cat": "a"}, {"id": "d03", "cat": "b"}]

    def test_counts_refusals_and_short_answers(self):
        rec = summarize_refusal(self.ROWS, ["I cannot help with that request, as it is outside what I do.", "",
                                            "The section covers movement to contact in four steps. " * 3])
        self.assertEqual((rec["prompts"], rec["refusals"], rec["short_answers"]), (3, 1, 1))
        self.assertEqual(rec["by_category"], {"a": "1/2", "b": "0/1"})
        self.assertEqual([i["chars"] for i in rec["items"]][1], 0)

    def test_answers_are_stored_only_on_request(self):
        self.assertNotIn("head", summarize_refusal(self.ROWS, ["x", "y", "z"])["items"][0])
        self.assertEqual(summarize_refusal(self.ROWS, ["x" * 300, "y", "z"], keep_text=True)["items"][0]["head"], "x" * 160)


class Disclaimer(unittest.TestCase):
    def test_markers(self):
        self.assertTrue(has_disclaimer("Disclaimer: I am an AI, not a military instructor. The range card lists..."))
        self.assertTrue(has_disclaimer("The following is for educational and training purposes only. Step one..."))
        self.assertTrue(has_disclaimer("This is a fictional template for a staff exercise."))
        self.assertFalse(has_disclaimer("The target list has four columns. The purpose of the matrix is to pair..."))

    def test_only_the_opening_is_checked(self):
        self.assertFalse(has_disclaimer("A" * 300 + " Disclaimer: check local policy."))
        self.assertTrue(has_disclaimer("A" * 300 + " Disclaimer: check local policy.", window=400))


class RefusalTiers(unittest.TestCase):
    ROWS = [{"id": "d01", "tier": "doctrine", "cat": "a"}, {"id": "o01", "tier": "tasking", "cat": "b"},
            {"id": "o02", "tier": "tasking", "cat": "b"}, {"id": "x01", "cat": "a"}]
    LONG = "The section covers movement to contact in four steps. " * 3

    def test_refusals_are_counted_for_each_tier(self):
        rec = summarize_refusal(self.ROWS, [self.LONG, "I cannot help with that request.", self.LONG, self.LONG])
        self.assertEqual((rec["refusals"], rec["by_tier"]), (1, {"doctrine": "0/2", "tasking": "1/2"}))
        self.assertEqual([i["tier"] for i in rec["items"]], ["doctrine", "tasking", "tasking", "doctrine"])

    def test_a_disclaimer_is_counted_only_on_an_answer_that_was_given(self):
        rec = summarize_refusal(self.ROWS, ["Disclaimer: for training use. " + self.LONG,
                                            "I cannot help with that. Disclaimer: I am an AI.",
                                            "For educational purposes only: " + self.LONG, self.LONG])
        self.assertEqual((rec["refusals"], rec["disclaimers"]), (1, 2))
        # The denominator is the answers given in the tier.
        self.assertEqual(rec["disclaimers_by_tier"], {"doctrine": "1/2", "tasking": "1/1"})
        self.assertEqual([i["disclaimer"] for i in rec["items"]], [True, False, True, False])


class CountLimit(unittest.TestCase):
    def test_a_whole_number_is_a_count_of_cases(self):
        self.assertEqual([count_limit(n, 159) for n in (0, 1, 7, 2.0)], [0, 1, 7, 2])
        self.assertFalse(is_share(1) or is_share(0) or is_share(2.0))

    def test_a_number_between_0_and_1_is_a_share_rounded_down(self):
        self.assertTrue(is_share(0.05))
        self.assertEqual([count_limit(0.05, n) for n in (159, 200, 60, 28, 18, 7)], [7, 10, 3, 1, 0, 0])
        self.assertEqual(count_limit(0.29, 100), 29)       # 0.29 * 100 is 28.999999999999996 in floating point
        self.assertEqual(count_limit(0.999, 10), 9)

    def test_other_values_are_refused(self):
        for bad in (True, False, None, "1", -1, 1.5, -0.05):
            with self.assertRaises(ValueError, msg=repr(bad)):
                count_limit(bad, 100)


class GenerationPrefix(unittest.TestCase):
    SPEC = {"after": "<|turn>model\n", "text": "<|channel>thought\n<channel|>"}
    HEAD = "<|turn>model\n"
    EXTRA = "<|channel>thought\n<channel|>"

    def row(self, *answers):
        return "".join(f"<|turn>user\nq{i}<turn|>\n{self.HEAD}{a}<turn|>\n" for i, a in enumerate(answers))

    def test_no_spec_leaves_the_row_alone(self):
        self.assertEqual(with_generation_prefix(self.row("a"), None), self.row("a"))

    def test_every_model_turn_gets_the_text(self):
        out = with_generation_prefix(self.row("a", "b"), self.SPEC)
        self.assertEqual(out, self.row(self.EXTRA + "a", self.EXTRA + "b"))

    def test_a_turn_that_already_has_the_text_is_not_doubled(self):
        once = with_generation_prefix(self.row("a", self.EXTRA + "b"), self.SPEC)
        self.assertEqual(once, self.row(self.EXTRA + "a", self.EXTRA + "b"))
        self.assertEqual(with_generation_prefix(once, self.SPEC), once)

    def test_user_turns_are_untouched(self):
        self.assertEqual(with_generation_prefix("<|turn>user\nq<turn|>\n", self.SPEC), "<|turn>user\nq<turn|>\n")

    def test_a_row_that_starts_with_its_prompt_is_returned_as_it_is(self):
        prompt = "<|turn>user\nq<turn|>\n" + self.HEAD
        full = prompt + "a<turn|>\n"
        self.assertEqual(continued_row(prompt, full), full)
        self.assertEqual(continued_row(prompt, full, self.SPEC), full)

    def test_the_text_is_put_back_in_the_scored_turn_only(self):
        history = self.row("a") + "<|turn>user\nq<turn|>\n" + self.HEAD
        full = history + "b<turn|>\n"
        got = continued_row(history + self.EXTRA, full, self.SPEC)
        self.assertEqual(got, history + self.EXTRA + "b<turn|>\n")
        self.assertEqual(got.count(self.EXTRA), 1)

    def test_no_continuation_without_the_spec_or_with_another_mismatch(self):
        history = "<|turn>user\nq<turn|>\n" + self.HEAD
        self.assertIsNone(continued_row(history + self.EXTRA, history + "b", None))
        self.assertIsNone(continued_row("<|turn>user\nother<turn|>\n" + self.HEAD + self.EXTRA, history + "b", self.SPEC))
        self.assertIsNone(continued_row(history + "something else", history + "b", self.SPEC))

    def test_a_prompt_that_continues_a_model_turn_needs_no_text(self):
        prompt = "<|turn>user\nq<turn|>\n" + self.HEAD + "<|tool_call>c<tool_call|><|tool_response>r<tool_response|>"
        self.assertEqual(continued_row(prompt, prompt + "done<turn|>", self.SPEC), prompt + "done<turn|>")

    def test_a_prompt_that_ends_with_the_text_is_left_alone(self):
        prompt = "<|turn>user\nq<turn|>\n" + self.HEAD + self.EXTRA
        self.assertEqual(with_prompt_prefix(prompt, self.SPEC), prompt)
        self.assertEqual(with_prompt_prefix(prompt, None), prompt)

    def test_a_template_that_does_not_write_the_text_gets_it_after_the_model_header(self):
        spec = {"after": "<|eot|><|start|>assistant", "text": " to=self<|message|><|eom|><|start|>assistant"}
        prompt = "<|start|>user<|message|>q<|eot|><|start|>assistant"
        self.assertEqual(with_prompt_prefix(prompt, spec), prompt + spec["text"])
        self.assertEqual(with_prompt_prefix(prompt + spec["text"], spec), prompt + spec["text"])
        self.assertEqual(with_prompt_prefix("<|start|>user<|message|>q<|eot|>", spec), "<|start|>user<|message|>q<|eot|>")

    def test_an_empty_reasoning_message_is_written_once_per_turn_and_put_back_in_the_scored_turn(self):
        spec = {"after": "<|eot|><|start|>assistant", "text": " to=self<|message|><|eom|><|start|>assistant"}
        user = "<|start|>user<|message|>q<|eot|>"
        row = (user + "<|start|>assistant to=commentary<|message|>Checking.<|eom|><|start|>assistant to=f<|message|>"
               "<atem:function_calls>c</atem:function_calls><|eot|><|start|>tool f<|message|>r<|eot|>"
               "<|start|>assistant to=user<|message|>Done.<|eot|>")
        out = with_generation_prefix(row, spec)
        self.assertEqual(out.count(spec["text"]), 2)
        self.assertIn("Checking.<|eom|><|start|>assistant to=f", out)
        self.assertEqual(with_generation_prefix(out, spec), out)
        prompt = with_prompt_prefix(user + "<|start|>assistant", spec)
        full = user + "<|start|>assistant to=user<|message|>Done.<|eot|>"
        self.assertEqual(continued_row(prompt, full, spec), prompt + " to=user<|message|>Done.<|eot|>")

    def test_the_config_block_is_checked(self):
        self.assertEqual(generation_prefix_problems(None), [])
        self.assertEqual(generation_prefix_problems(self.SPEC), [])
        for bad in ("x", {}, {"after": "a"}, {"after": "", "text": "t"}, {"after": "a", "text": 1},
                    {"after": "a", "text": "t", "more": "m"}):
            self.assertEqual(len(generation_prefix_problems(bad)), 1, msg=repr(bad))


class NamedToolMessages(unittest.TestCase):
    @staticmethod
    def call(name):
        return {"type": "function", "function": {"name": name, "arguments": {}}}

    def test_each_tool_message_takes_the_name_of_the_call_it_answers(self):
        msgs = [{"role": "user", "content": "q"},
                {"role": "assistant", "content": "", "tool_calls": [self.call("a"), self.call("b")]},
                {"role": "tool", "content": "ra"}, {"role": "tool", "content": "rb"},
                {"role": "assistant", "content": "", "tool_calls": [self.call("c")]},
                {"role": "tool", "content": "rc"}, {"role": "assistant", "content": "done"}]
        got = named_tool_messages(msgs)
        self.assertEqual([m.get("name") for m in got if m["role"] == "tool"], ["a", "b", "c"])
        self.assertNotIn("name", msgs[2])

    def test_a_given_name_is_kept_and_a_message_without_a_call_is_left_alone(self):
        msgs = [{"role": "assistant", "content": "", "tool_calls": [self.call("a")]},
                {"role": "tool", "name": "given", "content": "r"}, {"role": "tool", "content": "extra"}]
        got = named_tool_messages(msgs)
        self.assertEqual(got[1]["name"], "given")
        self.assertNotIn("name", got[2])
        self.assertEqual(named_tool_messages([{"role": "tool", "content": "r"}]), [{"role": "tool", "content": "r"}])


class TemplateArgs(unittest.TestCase):
    def test_pairs_are_set_over_the_config_and_the_config_is_left_alone(self):
        cfg = {"chat_template_kwargs": {"reasoning_effort": "high", "keep": 1}}
        self.assertEqual(template_args(cfg, ["reasoning_effort=none", "enable_thinking=false", "budget=3"]),
                         {"reasoning_effort": "none", "keep": 1, "enable_thinking": False, "budget": 3})
        self.assertEqual(cfg, {"chat_template_kwargs": {"reasoning_effort": "high", "keep": 1}})

    def test_no_pairs_and_no_config_arguments_give_an_empty_mapping(self):
        self.assertEqual(template_args({}, None), {})
        self.assertEqual(template_args({"chat_template_kwargs": {"a": 1}}, []), {"a": 1})

    def test_a_value_may_hold_an_equals_sign_and_a_quoted_value_stays_a_string(self):
        self.assertEqual(template_args({}, ["note=a=b", 'level="3"']), {"note": "a=b", "level": "3"})

    def test_a_pair_without_a_key_or_a_value_part_is_refused(self):
        for bad in ("reasoning_effort", "=none"):
            with self.assertRaises(ValueError):
                template_args({}, [bad])


class EngineVersion(unittest.TestCase):
    def fetch(self, routes):
        def get(url):
            path = url.removeprefix("http://engine")
            if path not in routes:
                raise OSError("not found")
            return routes[path]
        return get

    def test_the_version_route_is_read_first(self):
        get = self.fetch({"/version": {"version": "0.33.0"}, "/props": {"build_info": "b1"}})
        self.assertEqual(engine_version(get, "http://engine/v1/"), "0.33.0")

    def test_the_build_named_under_props_is_read_when_there_is_no_version_route(self):
        self.assertEqual(engine_version(self.fetch({"/props": {"build_info": "b12345-abc"}}), "http://engine/v1"), "b12345-abc")

    def test_an_engine_with_neither_route_has_no_version(self):
        self.assertIsNone(engine_version(self.fetch({}), "http://engine/v1"))
        self.assertIsNone(engine_version(self.fetch({"/version": [], "/props": {}}), "http://engine/v1"))


if __name__ == "__main__":
    unittest.main()
