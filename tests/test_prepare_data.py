"""Repeat handling of the data stage (scripts/02_prepare_data.py)."""
import unittest

import _paths

prep = _paths.load_script("02_prepare_data.py")


def rec(text, source="domain", suffix=""):
    return {"source": source, "system_suffix": suffix, "tools": None,
            "messages": [{"role": "user", "content": text}, {"role": "assistant", "content": "ok"}]}


class Repeats(unittest.TestCase):
    def test_word_for_word_repeats_are_dropped_and_order_is_kept(self):
        rows = [rec("a"), rec("b"), rec("a"), rec("c"), rec("b"), rec("a")]
        kept, dropped = prep.without_repeats(rows)
        self.assertEqual([r["messages"][0]["content"] for r in kept], ["a", "b", "c"])
        self.assertEqual(dropped, 3)

    def test_a_set_without_repeats_is_returned_unchanged(self):
        rows = [rec("a"), rec("b"), rec("c")]
        kept, dropped = prep.without_repeats(rows)
        self.assertEqual((kept, dropped), (rows, 0))

    def test_a_different_answer_or_system_text_is_a_different_record(self):
        other = rec("a")
        other["messages"][1]["content"] = "different"
        self.assertEqual(prep.without_repeats([rec("a"), other, rec("a", suffix=" policy")])[1], 0)

    def test_repeats_left_in_the_written_set_are_counted_by_source(self):
        rows = [rec("a"), rec("s", "canary"), rec("s", "canary"), rec("s", "canary"), rec("g", "guardrail"),
                rec("g", "guardrail"), rec("a", "tools")]
        self.assertEqual(prep.repeats_by_source(rows), {"canary": 2, "guardrail": 1})
        self.assertEqual(prep.repeats_by_source([rec("a"), rec("b")]), {})


if __name__ == "__main__":
    unittest.main()
