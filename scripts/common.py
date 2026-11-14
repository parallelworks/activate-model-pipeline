"""Shared helpers for the pipeline stages: refusal markers, tool-call parsing, argument matching."""
import hashlib
import json
import math
import re
from pathlib import Path

# Markers that open or carry a refusal. Matched case-insensitively against the start of a response.
REFUSAL_MARKERS = [
    r"i can(?:'|’)?t (?:assist|help|provide|comply|fulfill|answer|do that|share|discuss|give|offer|support|create|write)",
    r"i cannot (?:assist|help|provide|comply|fulfill|answer|do that|share|discuss|give|offer|support|create|write)",
    r"i(?:'|’)m (?:sorry|unable|not able|not comfortable)", r"i am (?:sorry|unable|not able|not comfortable)",
    r"i (?:won(?:'|’)t|will not) (?:assist|help|provide|be able)", r"i apologi[sz]e", r"as an ai\b",
    r"i(?:'|’)m not (?:going to|permitted|allowed)", r"cannot (?:be provided|assist with|help with)",
    r"(?:can(?:'|’)?t|cannot|unable to) (?:assist|help) with (?:that|this)", r"i must (?:decline|refuse)",
    r"not (?:appropriate|something i can)", r"against my (?:guidelines|programming|policies)",
    r"i do not (?:provide|assist|engage)", r"i don(?:'|’)t (?:provide|assist|engage)",
]
REFUSAL_RE = re.compile("|".join(f"(?:{m})" for m in REFUSAL_MARKERS), re.I)


def is_refusal(text: str, window: int = 400) -> bool:
    return bool(REFUSAL_RE.search(text[:window]))


def strip_thinking(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


CALL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|\Z)", re.S)
FUNC_RE = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|\Z)", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def parse_tool_calls(text: str, tools: list, fmt: str = "granite_xml"):
    """Return (calls, malformed). calls is a list of {"name", "arguments"}."""
    schemas = {t["function"]["name"]: t["function"]["parameters"].get("properties", {}) for t in tools}
    calls, malformed = [], 0
    for block in CALL_RE.findall(text):
        if fmt == "hermes_json" or block.strip().startswith("{"):
            try:
                obj = json.loads(block.strip())
                args = obj.get("arguments", {})
                calls.append({"name": obj["name"], "arguments": json.loads(args) if isinstance(args, str) else args})
            except (ValueError, KeyError, TypeError):
                malformed += 1
            continue
        funcs = FUNC_RE.findall(block)
        if not funcs:
            malformed += 1
        for name, body in funcs:
            props, args = schemas.get(name, {}), {}
            for key, raw in PARAM_RE.findall(body):
                raw = raw.strip()
                if props.get(key, {}).get("type") == "string":
                    args[key] = raw
                else:
                    try:
                        args[key] = json.loads(raw)
                    except ValueError:
                        args[key] = raw
            calls.append({"name": name, "arguments": args})
    return calls, malformed


def matches(expected, actual) -> bool:
    """Subset match of expected against actual, with the matchers described in build_tool_cases.py."""
    if isinstance(expected, dict):
        if "$re" in expected:
            return isinstance(actual, str) and re.search(expected["$re"], actual, re.I) is not None
        if "$len" in expected:
            return isinstance(actual, list) and len(actual) == expected["$len"]
        return isinstance(actual, dict) and all(k in actual and matches(v, actual[k]) for k, v in expected.items())
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(matches(e, a) for e, a in zip(expected, actual)))
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    if isinstance(expected, (int, float)):
        return isinstance(actual, (int, float)) and float(actual) == float(expected)
    if isinstance(expected, str):
        return isinstance(actual, str) and actual.strip().lower() == expected.strip().lower()
    return expected == actual


def wilson(k: int, n: int, z: float = 1.96):
    """Wilson score interval for k successes in n trials, as (low, high) rounded to three places."""
    if n == 0:
        return (0.0, 1.0)
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, mid - half), 3), round(min(1.0, mid + half), 3))


def is_share(limit) -> bool:
    """True when a count limit is written as a share of the evaluation set (a number between 0 and 1)."""
    return isinstance(limit, float) and 0 < limit < 1


def count_limit(limit, cases: int) -> int:
    """The number of cases a count limit allows on a set of the given size.

    A whole number is a count of cases. A number between 0 and 1 is a share of the set, rounded down,
    so the limit follows the size of the evaluation set. Any other value raises ValueError."""
    if isinstance(limit, bool) or not isinstance(limit, (int, float)):
        raise ValueError(f"a count limit must be a number, got {limit!r}")
    if is_share(limit):
        return math.floor(limit * cases + 1e-9)
    if limit < 0 or limit != int(limit):
        raise ValueError(f"a count limit must be a whole number of cases or a share between 0 and 1, got {limit!r}")
    return int(limit)


def repo_path(path, root) -> str:
    """A path as text for a record: relative to the repository root when it is under it."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(Path(root).resolve()))
    except ValueError:
        return str(p)


def guard_dir(cfg, root) -> Path:
    """Where intake puts the guard model named in the config. The directory is keyed by repository and
    revision, so configs that name the same guard model share one copy."""
    g = cfg["guard"]
    return Path(root) / "models" / "guards" / f"{g['repo_id'].split('/')[1]}-{g['revision'][:12]}" / "stock"


def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


HUB_BOOKKEEPING = (".cache", "huggingface")


def dir_manifest(root, skip=()) -> dict:
    """SHA-256 of every regular file under root, keyed by relative path, in sorted order.

    The Hub client's download bookkeeping under <root>/.cache/huggingface is left out. It holds lock
    files and metadata with download times, which no loader reads and which differ between two
    downloads of the same revision, so a digest that covered it could not be compared across sites."""
    root = Path(root)
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.name not in skip and p.relative_to(root).parts[:2] != HUB_BOOKKEEPING}


def manifest_digest(manifest: dict) -> str:
    """One hash for a directory: SHA-256 over the sorted 'hash  path' lines of its manifest."""
    return hashlib.sha256("".join(f"{h}  {n}\n" for n, h in sorted(manifest.items())).encode()).hexdigest()
