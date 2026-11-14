"""Refusal markers, tool-call parsing and argument matching (scripts/common.py)."""
import unittest

import _paths  # noqa: F401
from common import count_limit, is_refusal, is_share, matches, parse_tool_calls, strip_thinking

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


if __name__ == "__main__":
    unittest.main()
