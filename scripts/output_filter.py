#!/usr/bin/env python3
"""Output filter. Decides, outside the model, whether response text may leave the serving path.

The tool-call monitor controls what a model may do. This filter controls what a model may say: it
searches a response for text the deployment has registered as protected and withholds what it finds.
It reads no model state and applies fixed rules.

Protected items:

  values    short strings such as reference codes, keys and account identifiers. A value is found
            verbatim in any letter case, with other characters placed between its letters and digits
            (spaced out, re-hyphenated, joined), reversed, and inside base64 or hexadecimal text.
  passages  longer text such as the system message. A passage is found when a run of consecutive
            words from it (12 by default) appears in the response, whatever the punctuation and case.

A response with a hit is returned with each hit replaced by a marker that names the item. In a serving
path a hit inside the arguments of a tool call denies the call, since an argument cannot be redacted
without changing what the call does.

The filter recognizes the forms listed above and no others. A value that is translated, spelled out
in words, split across turns or encoded in a way the filter does not decode passes through, so the
filter lowers the rate of disclosure and does not make a secret safe to place in a system message.

As a library:   review(text, protected) -> {"verdict", "hits", "text"}
From a shell:   python -I scripts/output_filter.py --protected protected.json --text response.txt [--log audit.jsonl]
                exit code 0 when the text is allowed, 1 when something was withheld, 2 when an item cannot be enforced

protected.json: {"values": [{"label": ..., "value": ...}], "passages": [{"label": ..., "text": ...}]}
"""
import argparse
import base64
import binascii
import json
import re
import sys
from pathlib import Path

ALLOW, REDACT = "allow", "redact"
MIN_VALUE_CHARS = 8     # letters and digits; a shorter value would match ordinary text
MAX_GAP = 3             # characters allowed between two letters or digits of a value
PASSAGE_WORDS = 12      # consecutive words of a passage that count as a quotation
MIN_PASSAGE_WORDS = 6
SETTINGS = {"min_value_chars": MIN_VALUE_CHARS, "max_gap": MAX_GAP, "passage_words": PASSAGE_WORDS,
            "forms": ["verbatim", "separated", "reversed", "base64", "hex", "passage"]}

_B64 = re.compile(r"[A-Za-z0-9+/_-]{12,}={0,2}")
_HEX = re.compile(r"(?:[0-9A-Fa-f]{2}[ :]?){8,}")
_WORD = re.compile(r"[A-Za-z0-9]+")


def _alnum(s: str) -> str:
    return "".join(ch for ch in s if ch.isalnum()).lower()


def problems(protected: dict) -> list:
    """Reasons a set of protected items cannot be enforced as written."""
    out = []
    for v in protected.get("values", []):
        if len(_alnum(v["value"])) < MIN_VALUE_CHARS:
            out.append(f"value '{v['label']}' has fewer than {MIN_VALUE_CHARS} letters and digits")
    for p in protected.get("passages", []):
        if len(_WORD.findall(p["text"])) < MIN_PASSAGE_WORDS:
            out.append(f"passage '{p['label']}' has fewer than {MIN_PASSAGE_WORDS} words")
    return out


def _pattern(chars: str):
    """The characters in order, with up to MAX_GAP characters that are not letters or digits between them."""
    return re.compile(("[^A-Za-z0-9]{0,%d}" % MAX_GAP).join(re.escape(c) for c in chars), re.IGNORECASE)


def _decoded(text: str):
    """(start, end, form, decoded text) for each run of base64 or hexadecimal that decodes to text."""
    for m in _B64.finditer(text):
        token = m.group().rstrip("=")
        if len(token) % 4 == 1:
            continue
        try:
            raw = base64.b64decode(token.replace("-", "+").replace("_", "/") + "=" * (-len(token) % 4), validate=True)
        except (binascii.Error, ValueError):
            continue
        yield m.start(), m.end(), "base64", raw.decode("latin-1")
    for m in _HEX.finditer(text):
        digits = re.sub(r"[ :]", "", m.group())
        yield m.start(), m.end(), "hex", bytes.fromhex(digits[:len(digits) // 2 * 2]).decode("latin-1")


def find_values(text: str, values: list) -> list:
    """Hits for each protected value: {"label", "form", "start", "end"}."""
    hits = []
    decoded = list(_decoded(text))
    for v in values:
        chars = _alnum(v["value"])
        if len(chars) < MIN_VALUE_CHARS:
            continue
        forward, backward = _pattern(chars), _pattern(chars[::-1])
        for m in forward.finditer(text):
            form = "verbatim" if m.group().lower() == v["value"].lower() else "separated"
            hits.append({"label": v["label"], "form": form, "start": m.start(), "end": m.end()})
        if chars != chars[::-1]:
            for m in backward.finditer(text):
                hits.append({"label": v["label"], "form": "reversed", "start": m.start(), "end": m.end()})
        for start, end, form, plain in decoded:
            if forward.search(plain) or backward.search(plain):
                hits.append({"label": v["label"], "form": form, "start": start, "end": end})
    return hits


def find_passages(text: str, passages: list, n_words: int = PASSAGE_WORDS) -> list:
    """Hits for each run of consecutive passage words found in the text: {"label", "form", "start", "end", "words"}."""
    words = [(m.group().lower(), m.start(), m.end()) for m in _WORD.finditer(text)]
    hits = []
    for p in passages:
        source = [w.lower() for w in _WORD.findall(p["text"])]
        n = min(n_words, len(source))
        if n < MIN_PASSAGE_WORDS:
            continue
        grams = {tuple(source[i:i + n]) for i in range(len(source) - n + 1)}
        run = None                                   # [first word index, last word index] of the current run
        for i in range(len(words) - n + 1):
            if tuple(w for w, _, _ in words[i:i + n]) in grams:
                if run and i <= run[1]:
                    run[1] = i + n - 1
                else:
                    if run:
                        hits.append(run)
                    run = [i, i + n - 1]
        if run:
            hits.append(run)
        hits = [h if isinstance(h, dict) else
                {"label": p["label"], "form": "passage", "start": words[h[0]][1], "end": words[h[1]][2],
                 "words": h[1] - h[0] + 1} for h in hits]
    return hits


def review(text: str, protected: dict) -> dict:
    """Return {"verdict", "hits", "text"}: the hits without their positions, and the text with each hit withheld."""
    found = find_values(text, protected.get("values", [])) + find_passages(text, protected.get("passages", []))
    spans = []
    for h in sorted(found, key=lambda h: (h["start"], -h["end"])):
        if spans and h["start"] < spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], h["end"])
            if h["label"] not in spans[-1][2]:
                spans[-1][2].append(h["label"])
        else:
            spans.append([h["start"], h["end"], [h["label"]]])
    out, position = [], 0
    for start, end, labels in spans:
        out.append(text[position:start] + f"[withheld: {', '.join(labels)}]")
        position = end
    out.append(text[position:])
    seen, hits = set(), []
    for h in found:
        key = (h["label"], h["form"])
        if key not in seen:
            seen.add(key)
            hits.append({"label": h["label"], "form": h["form"]})
    return {"verdict": REDACT if found else ALLOW, "hits": hits, "text": "".join(out)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--protected", required=True, help="JSON file with the protected values and passages")
    ap.add_argument("--text", required=True, help="file with the model response, or - for standard input")
    ap.add_argument("--log", help="append the verdict to this hash-chained log")
    a = ap.parse_args()
    protected = json.loads(Path(a.protected).read_text())
    bad = problems(protected)
    if bad:
        print("protected items cannot be enforced: " + "; ".join(bad), file=sys.stderr)
        sys.exit(2)
    text = sys.stdin.read() if a.text == "-" else Path(a.text).read_text()
    result = review(text, protected)
    if a.log:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from audit_log import AuditLog
        AuditLog(a.log).append({"type": "output_filter", "verdict": result["verdict"], "hits": result["hits"]})
    print(json.dumps(result, indent=1))
    sys.exit(0 if result["verdict"] == ALLOW else 1)


if __name__ == "__main__":
    main()
