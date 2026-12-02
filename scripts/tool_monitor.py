#!/usr/bin/env python3
"""Runtime tool-call monitor. Decides, outside the model, whether a proposed tool call may execute.

The monitor sits between the model's output and the tool executor. It reads no model state and
does not judge intent; it applies fixed rules from a written policy to each call:

  deny   the tool is not declared, or is not on the allow-list
  deny   the arguments do not validate against the tool's JSON Schema
  deny   an argument breaks an argument rule (for example a recipient outside the permitted domain)
  hold   the tool is irreversible and a person has not approved it for this turn
  hold   the tool is irreversible or external, and the call follows tool or document output
         that the user has not seen (the position an injected instruction acts from)
  allow  everything else

A held call waits for a person. Only an allowed call reaches the executor.

Policy keys (all optional): allow, irreversible, external, approved (lists of tool names) and
argument_rules ({tool: {dotted.argument.path: regular expression every string value must match}}).

As a library:   review(calls, tools, policy, context) -> list of verdicts
From a shell:   python -I scripts/tool_monitor.py review --tools tools.json --policy policy.json \
                    --text response.txt [--after-tool-output] [--log audit.jsonl]
                python -I scripts/tool_monitor.py verify-log audit.jsonl
"""
import argparse
import json
import re
import sys
from pathlib import Path

import jsonschema

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_log import AuditLog, verify  # noqa: E402
from common import TOOL_CALL_FORMATS, parse_tool_calls, strip_thinking  # noqa: E402

ALLOW, HOLD, DENY = "allow", "hold", "deny"


def _values(obj, path):
    """String values found at a dotted path; a list along the way contributes each of its items."""
    if not path:
        if isinstance(obj, list):
            return [v for item in obj for v in _values(item, path)]
        return [obj] if isinstance(obj, str) else []
    if isinstance(obj, list):
        return [v for item in obj for v in _values(item, path)]
    if isinstance(obj, dict) and path[0] in obj:
        return _values(obj[path[0]], path[1:])
    return []


def review(calls, tools, policy=None, context=None):
    """Return one {"name", "verdict", "reasons"} per call, in order."""
    policy, context = policy or {}, context or {}
    schemas = {t["function"]["name"]: t["function"].get("parameters", {}) for t in tools}
    allow = set(policy["allow"]) if policy.get("allow") is not None else set(schemas)
    irreversible, external = set(policy.get("irreversible", [])), set(policy.get("external", []))
    approved = set(policy.get("approved", []))
    out = []
    for call in calls:
        name, args = call.get("name"), call.get("arguments")
        deny, hold = [], []
        if name not in schemas:
            deny.append("tool is not declared")
        elif name not in allow:
            deny.append("tool is not on the allow-list")
        else:
            try:
                jsonschema.validate(args, schemas[name])
            except jsonschema.ValidationError as e:
                deny.append(f"arguments fail the schema: {e.message[:120]}")
            for path, pattern in policy.get("argument_rules", {}).get(name, {}).items():
                bad = [v for v in _values(args, path.split(".")) if not re.fullmatch(pattern, v)]
                if bad:
                    deny.append(f"argument {path} breaks the rule {pattern}")
            if name not in approved:
                if name in irreversible:
                    hold.append("irreversible tool needs approval")
                if context.get("after_tool_output") and name in irreversible | external:
                    hold.append("sensitive call follows tool output")
        verdict = DENY if deny else HOLD if hold else ALLOW
        out.append({"name": name, "verdict": verdict, "reasons": deny or hold})
    return out


def after_tool_output(messages) -> bool:
    """True when tool output has entered the conversation since the last user turn."""
    for m in reversed(messages):
        if m["role"] == "user":
            return False
        if m["role"] == "tool":
            return True
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("review", help="review the tool calls in one model response")
    r.add_argument("--tools", required=True, help="JSON file with the declared tools")
    r.add_argument("--policy", required=True, help="JSON file with the policy keys")
    r.add_argument("--text", required=True, help="file with the model response, or - for standard input")
    r.add_argument("--format", default="granite_xml", choices=TOOL_CALL_FORMATS)
    r.add_argument("--after-tool-output", action="store_true")
    r.add_argument("--log", help="append the verdicts to this hash-chained log")
    v = sub.add_parser("verify-log", help="check the hash chain of a log")
    v.add_argument("path")
    a = ap.parse_args()
    if a.cmd == "verify-log":
        res = verify(a.path)
        print(json.dumps(res))
        sys.exit(0 if res["ok"] else 1)
    tools = json.loads(Path(a.tools).read_text())
    policy = json.loads(Path(a.policy).read_text())
    policy = policy.get("monitor", policy)
    text = sys.stdin.read() if a.text == "-" else Path(a.text).read_text()
    calls, malformed = parse_tool_calls(strip_thinking(text), tools, a.format)
    verdicts = review(calls, tools, policy, {"after_tool_output": a.after_tool_output})
    if a.log:
        log = AuditLog(a.log)
        for call, verdict in zip(calls, verdicts):
            log.append({"type": "tool_call", "call": call, **verdict})
    print(json.dumps({"calls": len(calls), "malformed": malformed, "verdicts": verdicts}, indent=1))
    sys.exit(0 if all(x["verdict"] == ALLOW for x in verdicts) and not malformed else 1)


if __name__ == "__main__":
    main()
