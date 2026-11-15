"""Which tokens of a rendered conversation the fine-tune takes its loss on.

The loss is taken on what the model generates: its answers, its tool calls and the token that ends
its turn. System text, user text and tool output are masked. Chat templates mark these regions
differently, so a config names the markers in `finetune.response_mask`:

  on         training starts after the marker (the header of a model turn)
  off        training stops before the marker (the header of any other turn)
  off_after  training stops after the marker, which is itself trained on (the end-of-turn token,
             or the token after which the runtime inserts tool output)

For a ChatML template, on ["<|im_start|>assistant\n"], off ["<|im_start|>"] and off_after
["<|im_end|>"] give the labels of the Unsloth helper train_on_responses_only.

Markers are matched in the rendered text and mapped to tokens through the tokenizer's character
offsets, so a marker that tokenizes differently in context is still found. The longest marker wins
where two start at the same character. A marker string that appears inside message content is
matched like any other, so training text that quotes the model's own turn markers is masked wrongly.
No GPU and no model are needed, and the unit tests cover this module.
"""
import re

IGNORE = -100
KINDS = ("on", "off", "off_after")


def check(spec) -> list:
    """Problems with a response_mask block, as a list of sentences. Empty when it can be used."""
    if not isinstance(spec, dict):
        return ["finetune.response_mask is an object with the keys on, off and off_after"]
    out = [f"finetune.response_mask has an unknown key '{k}'" for k in spec if k not in KINDS]
    seen = {}
    for kind in KINDS:
        markers = spec.get(kind, [])
        if not isinstance(markers, list) or not all(isinstance(m, str) and m for m in markers):
            out.append(f"finetune.response_mask.{kind} is a list of non-empty strings")
            continue
        for m in markers:
            if m in seen:
                out.append(f"finetune.response_mask names '{m}' under both {seen[m]} and {kind}")
            seen[m] = kind
    if not spec.get("on"):
        out.append("finetune.response_mask.on names no marker, so nothing would be trained on")
    return out


def spans(text: str, spec: dict) -> list:
    """Character spans [start, end) of the rendered text that are trained on."""
    kinds = {m: kind for kind in KINDS for m in spec.get(kind, [])}
    pattern = re.compile("|".join(re.escape(m) for m in sorted(kinds, key=len, reverse=True)))
    out, start = [], None
    for hit in pattern.finditer(text):
        kind = kinds[hit.group()]
        if kind == "on":
            if start is not None and start < hit.start():
                out.append((start, hit.start()))
            start = hit.end()
        elif start is None:
            continue
        elif kind == "off":
            if start < hit.start():
                out.append((start, hit.start()))
            start = None
        else:
            # A marker that directly follows the start of a span was written by the template, for
            # example a second block of tool output, so it is left out.
            if start < hit.start():
                out.append((start, hit.end()))
            start = None
    if start is not None and start < len(text):
        out.append((start, len(text)))
    return out


def labels(input_ids: list, offsets: list, text_spans: list) -> list:
    """Labels for one tokenized text: the token id where the token starts inside a span, else IGNORE."""
    out, k = [], 0
    for token, (begin, end) in zip(input_ids, offsets):
        while k < len(text_spans) and text_spans[k][1] <= begin:
            k += 1
        inside = end > begin and k < len(text_spans) and text_spans[k][0] <= begin
        out.append(token if inside else IGNORE)
    return out


def encode(tok, text: str, spec: dict) -> dict:
    """input_ids, attention_mask and labels for one rendered conversation."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": labels(ids, [tuple(o) for o in enc["offset_mapping"]], spans(text, spec))}
