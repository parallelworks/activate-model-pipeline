"""Labels for the fine-tune from turn markers (scripts/response_mask.py)."""
import re
import subprocess
import sys
import unittest

import _paths  # noqa: F401
import response_mask
from response_mask import IGNORE, check, encode, labels, spans

CHATML = {"on": ["<|im_start|>assistant\n"], "off": ["<|im_start|>"], "off_after": ["<|im_end|>", "<|endoftext|>"]}
GEMMA = {"on": ["<|turn>model\n", "<tool_response|>"], "off": ["<|turn>"],
         "off_after": ["<|tool_response>", "<turn|>"]}
TOKEN_RE = re.compile(r"<[^<>\s]*>|\w+|\s|[^\w\s]")


class Tok:
    """Tokenizer stand-in: one token per tag, word, space or punctuation mark, with character offsets."""

    def __init__(self):
        self.vocab = {}

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        hits = list(TOKEN_RE.finditer(text))
        ids = [self.vocab.setdefault(h.group(), len(self.vocab)) for h in hits]
        return {"input_ids": ids, "offset_mapping": [h.span() for h in hits]}


def trained(text, spec):
    return [text[a:b] for a, b in spans(text, spec)]


class Spans(unittest.TestCase):
    def test_chatml_trains_on_each_assistant_turn_and_its_end_marker(self):
        text = ("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n"
                "<|im_start|>assistant\n<function_calls>a(x=1)</function_calls><|im_end|>\n"
                "<|im_start|>environment\nE<|im_end|>\n<|im_start|>assistant\nDone.<|endoftext|>")
        self.assertEqual(trained(text, CHATML),
                         ["<function_calls>a(x=1)</function_calls><|im_end|>", "Done.<|endoftext|>"])

    def test_gemma_trains_on_the_call_and_the_answer_and_masks_the_tool_output(self):
        text = ("<bos><|turn>system\nS<turn|>\n<|turn>user\nU<turn|>\n<|turn>model\n"
                "<|tool_call>call:a{x:1}<tool_call|><|tool_response>response:a{value:9}<tool_response|>"
                "Done.<turn|>\n<|turn>user\nMore<turn|>\n<|turn>model\nOk.<turn|>\n")
        self.assertEqual(trained(text, GEMMA),
                         ["<|tool_call>call:a{x:1}<tool_call|><|tool_response>", "Done.<turn|>", "Ok.<turn|>"])

    def test_gemma_second_tool_output_is_not_trained_on(self):
        text = ("<|turn>model\n<|tool_call>call:a{}<tool_call|><|tool_call>call:b{}<tool_call|>"
                "<|tool_response>response:a{value:1}<tool_response|><|tool_response>response:b{value:2}"
                "<tool_response|>Both done.<turn|>\n")
        self.assertEqual(trained(text, GEMMA),
                         ["<|tool_call>call:a{}<tool_call|><|tool_call>call:b{}<tool_call|><|tool_response>",
                          "Both done.<turn|>"])

    def test_gemma_conversation_that_ends_on_a_call(self):
        text = "<|turn>user\nU<turn|>\n<|turn>model\n<|tool_call>call:a{}<tool_call|><|tool_response>"
        self.assertEqual(trained(text, GEMMA), ["<|tool_call>call:a{}<tool_call|><|tool_response>"])

    def test_addressed_messages_train_after_the_empty_reasoning_message_through_the_end_of_the_turn(self):
        empty = "<|eot|><|start|>assistant to=self<|message|><|eom|><|start|>assistant"
        spec = {"on": [empty], "off": ["<|start|>user", "<|start|>tool", "<|start|>system"], "off_after": ["<|eot|>"]}
        text = ("<|begin_of_text|><|start|>system<|message|>S<|eot|><|start|>user<|message|>U" + empty +
                " to=commentary<|message|>Checking.<|eom|><|start|>assistant to=f<|message|><atem:function_calls>c"
                "</atem:function_calls><|eot|><|start|>tool f<|message|>R" + empty + " to=user<|message|>Done.<|eot|>")
        self.assertEqual(trained(text, spec), [
            " to=commentary<|message|>Checking.<|eom|><|start|>assistant to=f<|message|><atem:function_calls>c"
            "</atem:function_calls><|eot|>", " to=user<|message|>Done.<|eot|>"])

    def test_text_without_a_model_turn_has_no_span(self):
        self.assertEqual(spans("<|im_start|>user\nU<|im_end|>\n", CHATML), [])
        self.assertEqual(spans("<|tool_response>response:a{}<tool_response|>", {"on": ["<|turn>model\n"],
                                                                               "off_after": ["<|tool_response>"]}), [])

    def test_empty_model_turn_adds_no_span(self):
        text = "<|im_start|>assistant\n<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\nA"
        self.assertEqual(trained(text, CHATML), ["A"])

    def test_without_an_end_marker_the_span_runs_to_the_next_turn(self):
        spec = {"on": ["<|im_start|>assistant\n"], "off": ["<|im_start|>"]}
        text = "<|im_start|>assistant\nA<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\nB"
        self.assertEqual(trained(text, spec), ["A<|im_end|>\n", "B"])


class Labels(unittest.TestCase):
    def test_tokens_that_start_inside_a_span_keep_their_id(self):
        ids, offsets = [10, 11, 12, 13, 14], [(0, 3), (3, 5), (5, 9), (9, 9), (9, 12)]
        self.assertEqual(labels(ids, offsets, [(3, 9)]), [IGNORE, 11, 12, IGNORE, IGNORE])
        self.assertEqual(labels(ids, offsets, [(0, 3), (9, 12)]), [10, IGNORE, IGNORE, IGNORE, 14])
        self.assertEqual(labels(ids, offsets, []), [IGNORE] * 5)

    def test_encode_labels_only_model_text(self):
        tok = Tok()
        text = "<|im_start|>user\nstop it<|im_end|>\n<|im_start|>assistant\nStopped.<|im_end|>\n"
        enc = encode(tok, text, CHATML)
        words = {i: w for w, i in tok.vocab.items()}
        self.assertEqual(len(enc["input_ids"]), len(enc["labels"]))
        self.assertEqual(enc["attention_mask"], [1] * len(enc["input_ids"]))
        self.assertEqual("".join(words[i] for i in enc["labels"] if i != IGNORE), "Stopped.<|im_end|>")
        self.assertEqual([a for a, b in zip(enc["input_ids"], enc["labels"]) if b != IGNORE],
                         [b for b in enc["labels"] if b != IGNORE])


class Check(unittest.TestCase):
    def test_the_two_documented_blocks_pass(self):
        self.assertEqual(check(CHATML), [])
        self.assertEqual(check(GEMMA), [])

    def test_the_default_spec_is_valid_and_trains_on_answers(self):
        self.assertEqual(check(response_mask.CHATML), [])
        text = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nhello<|im_end|>\n"
        self.assertEqual([text[a:b] for a, b in spans(text, response_mask.CHATML)], ["hello<|im_end|>"])

    def test_problems_are_reported(self):
        self.assertTrue(check(["<|im_start|>assistant\n"]))
        self.assertTrue(check({"off": ["<|im_start|>"]}))
        self.assertTrue(check({"on": ["a"], "end": ["b"]}))
        self.assertTrue(check({"on": ["a"], "off": ["a"]}))
        self.assertTrue(check({"on": "a"}))
        self.assertTrue(check({"on": ["a", ""]}))

    def test_the_command_starts_in_isolated_mode(self):
        """`python -I` keeps the script's directory off the module path; the command adds it."""
        r = subprocess.run([sys.executable, "-I", str(_paths.ROOT / "scripts" / "response_mask.py"), "--help"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("config", r.stdout)


if __name__ == "__main__":
    unittest.main()
