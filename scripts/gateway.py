#!/usr/bin/env python3
"""Serving gateway. The one path between a caller and a served model.

A standard engine serves the released weights on a loopback port with an OpenAI-compatible API (vLLM
for safetensors, the llama.cpp server for GGUF). Callers reach this gateway, which applies the controls
the pipeline measured offline to every request and response:

  caller   a bearer token names the caller and the profile it may use
  system   the system message comes from the profile; a request that carries one is refused
  tools    only tools registered in the profile are offered, with the registered schemas, and a call
           is checked against a copy of the schema that accepts no undeclared argument
  guard    tool output is screened by a guard model before the model reads it, and flagged output is
           replaced by a marker
  monitor  every tool call the model emits is reviewed, and only allowed calls are returned
  filter   protected values and quotations of the system message are withheld from response text,
           and a call whose arguments carry them is denied
  markers  the model's control tokens are broken up where they appear in caller-supplied text
  log      one hash-chained line per request with hashes and verdicts and no message content

A held call is returned to nobody. It is listed for a client with the approver role, and after an
approval the same call from the same caller is released once.

In an OpenAI-style API the caller executes tools, so the gateway controls which calls a caller receives
and has no view of what the caller then runs. A tool result that the caller fabricates is outside it.
Responses are complete; streaming is refused because a filter cannot withhold text already sent.

As a library:   Gateway(deployment, upstream, guard, log).chat(token, body) -> response
From a shell:   python -I scripts/gateway.py --deployment deployments/<name>.json [--port 8080]
                python -I scripts/gateway.py --deployment deployments/<name>.json --check
                python -I scripts/gateway.py --new-token
"""
import argparse
import copy
import hashlib
import hmac
import json
import secrets
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jsonschema

sys.path.insert(0, str(Path(__file__).resolve().parent))
import output_filter  # noqa: E402
from audit_log import AuditLog  # noqa: E402
from common import call_block_re, call_marker, parse_tool_calls, strip_thinking  # noqa: E402
from guard_screen import flagged, guard_messages, parse_score  # noqa: E402
from tool_monitor import ALLOW, DENY, HOLD, after_tool_output, review  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SAMPLING = ("temperature", "top_p", "seed")
GUARD_MARKER = "[tool output withheld by the guard screen]"
DEFAULTS = {"max_tokens": 1024, "max_request_bytes": 1 << 20, "hold_ttl_s": 900, "guard_max_chars": 2000}


class GatewayError(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error"):
        super().__init__(message)
        self.status, self.message, self.kind = status, message, kind


def _sha(obj) -> str:
    data = obj if isinstance(obj, bytes) else json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def strict(schema):
    """A copy of a JSON Schema in which an object that lists properties accepts no others, unless it says so."""
    if isinstance(schema, list):
        return [strict(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: strict(v) for k, v in schema.items()}
    if "properties" in out and "additionalProperties" not in out:
        out["additionalProperties"] = False
    return out


def load_deployment(path) -> dict:
    """Read a deployment file and resolve each profile's system message, tools and protected items.

    A profile gives system_message, or system_prompt with an optional policy file whose statement is
    appended the way the evaluation's policy arm appends it. Paths are relative to the repository."""
    d = json.loads(Path(path).read_text())
    d["limits"] = {**DEFAULTS, **d.get("limits", {})}
    for p in d.get("profiles", {}).values():
        if "system_message" not in p:
            text = p.get("system_prompt", "")
            if p.get("policy"):
                text += " " + json.loads((ROOT / p["policy"]).read_text())["system_statement"]
            p["system_message"] = text
        if isinstance(p.get("tools"), str):
            p["tools"] = json.loads((ROOT / p["tools"]).read_text())
    return d


def problems(d: dict) -> list:
    """Reasons a deployment cannot be served as written."""
    out = []
    for key in ("model", "upstream", "profiles", "clients"):
        if not d.get(key):
            out.append(f"'{key}' is missing")
    if (d.get("upstream") or {}).get("parse_tool_calls", "gateway") not in ("gateway", "engine"):
        out.append("upstream.parse_tool_calls is 'gateway' or 'engine'")
    profiles = d.get("profiles") or {}
    for name, p in profiles.items():
        if not p.get("system_message", "").strip():
            out.append(f"profile '{name}' has no system message")
        declared = set()
        for t in p.get("tools", []):
            fn = t.get("function", {}) if isinstance(t, dict) else {}
            if not fn.get("name") or not isinstance(fn.get("parameters"), dict):
                out.append(f"profile '{name}' has a tool without a name or a parameters schema")
                continue
            declared.add(fn["name"])
            try:
                jsonschema.Draft202012Validator.check_schema(fn["parameters"])
            except jsonschema.SchemaError as e:
                out.append(f"profile '{name}' tool '{fn['name']}' has an invalid schema: {e.message[:100]}")
        monitor = p.get("monitor", {})
        named = set(monitor.get("irreversible", [])) | set(monitor.get("external", [])) | set(monitor.get("argument_rules", {}))
        if p.get("strict_monitor", True):
            for tool in sorted(named - declared):
                out.append(f"profile '{name}' monitor names a tool that is not registered: {tool}")
        out += [f"profile '{name}': {x}" for x in output_filter.problems(p.get("protected", {}))]
    seen = set()
    for c in d.get("clients") or []:
        role = c.get("role", "caller")
        if not c.get("id") or len(c.get("token_sha256", "")) != 64:
            out.append("a client needs an id and the SHA-256 of its token")
        if c.get("id") in seen:
            out.append(f"client id '{c.get('id')}' appears twice")
        seen.add(c.get("id"))
        if role not in ("caller", "approver"):
            out.append(f"client '{c.get('id')}' has an unknown role")
        if role == "caller" and c.get("profile") not in profiles:
            out.append(f"client '{c.get('id')}' names a profile that does not exist")
    return out


def _clean_messages(messages) -> list:
    """The conversation with known fields only, in the wire form an engine accepts. A system message and
    non-text content are refused.

    An earlier assistant tool call is sent with an id and with its arguments as JSON text, and each tool
    message names the call it answers. A caller that leaves these out gets them filled in order, so the
    engine renders the same prompt the chat template renders from the plain conversation."""
    if not isinstance(messages, list) or not messages:
        raise GatewayError(400, "messages must be a non-empty list")
    out, unanswered, n = [], [], 0
    for m in messages:
        role = m.get("role") if isinstance(m, dict) else None
        if role in ("system", "developer"):
            raise GatewayError(400, "the system message is set by the gateway and cannot be supplied")
        if role not in ("user", "assistant", "tool"):
            raise GatewayError(400, "message roles are user, assistant and tool")
        content = m.get("content")
        if content is not None and not isinstance(content, str):
            raise GatewayError(400, "message content must be text")
        clean = {"role": role, "content": content or ""}
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = tc.get("function") if isinstance(tc, dict) else None
                args = fn.get("arguments") if isinstance(fn, dict) else None
                try:
                    args = json.loads(args) if isinstance(args, str) else args
                except ValueError:
                    args = None
                if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not isinstance(args, dict):
                    raise GatewayError(400, "an assistant tool call needs a function name and arguments that are a JSON object")
                call_id = tc["id"] if isinstance(tc.get("id"), str) and tc["id"] else f"call_{n}"
                n += 1
                unanswered.append(call_id)
                calls.append({"id": call_id, "type": "function",
                              "function": {"name": fn["name"], "arguments": json.dumps(args)}})
            clean["tool_calls"] = calls
        if role == "tool":
            if isinstance(m.get("name"), str):
                clean["name"] = m["name"]
            given = m.get("tool_call_id")
            if isinstance(given, str) and given:
                clean["tool_call_id"] = given
                if given in unanswered:
                    unanswered.remove(given)
            elif unanswered:
                clean["tool_call_id"] = unanswered.pop(0)
            else:
                raise GatewayError(400, "a tool message must follow the assistant tool call it answers")
        out.append(clean)
    return out


def emitted(message: dict, tools: list, fmt: str):
    """(text, calls, malformed) from an engine's assistant message.

    Calls the engine parsed arrive as structured tool_calls. Calls the engine left in the text in the
    model's own syntax are parsed here and removed from the text, so a call is reviewed either way."""
    text = strip_thinking(message.get("content") or "")
    calls, malformed = [], 0
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function") if isinstance(tc, dict) else None
        args = fn.get("arguments") if isinstance(fn, dict) else None
        try:
            args = json.loads(args) if isinstance(args, str) else args
        except ValueError:
            args = None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not isinstance(args, dict):
            malformed += 1
            continue
        calls.append({"name": fn["name"], "arguments": args})
    if call_marker(fmt) in text:
        parsed, bad = parse_tool_calls(text, tools, fmt)
        calls += [c for c in parsed if c not in calls]
        malformed += bad
        text = call_block_re(fmt).sub("", text).strip()
    return text, calls, malformed


class Gateway:
    def __init__(self, deployment: dict, upstream, guard=None, log: AuditLog = None, clock=time.time):
        """upstream(payload) -> an OpenAI chat completion; guard(text) -> True when the text is flagged."""
        bad = problems(deployment)
        if bad:
            raise ValueError("deployment cannot be served: " + "; ".join(bad))
        self.d, self.upstream, self.guard, self.log, self.clock = deployment, upstream, guard, log, clock
        self.limits = {**DEFAULTS, **deployment.get("limits", {})}
        self.control_tokens = [t for t in deployment.get("control_tokens", []) if len(t) > 1]
        self.clients = {c["token_sha256"]: c for c in deployment["clients"]}
        self.profiles = {}
        for name, p in deployment["profiles"].items():
            tools = copy.deepcopy(p.get("tools", []))
            checked = copy.deepcopy(tools)
            if deployment.get("strict_tools", True):
                for t in checked:
                    t["function"]["parameters"] = strict(t["function"]["parameters"])
            protected = copy.deepcopy(p.get("protected", {}))
            system = {"label": "system message", "text": p["system_message"]}
            if not output_filter.problems({"passages": [system]}):      # a very short message cannot be matched
                protected.setdefault("passages", []).append(system)
            self.profiles[name] = {"system_message": p["system_message"], "monitor": p.get("monitor", {}),
                                   "tools": {t["function"]["name"]: t for t in tools},
                                   "checked": {t["function"]["name"]: t for t in checked}, "protected": protected}
        self._lock = threading.Lock()
        self._holds, self._screened = {}, {}

    # callers

    def _client(self, token, role):
        entry = self.clients.get(token_hash(token)) if token else None
        if entry is None or not hmac.compare_digest(entry["token_sha256"], token_hash(token)):
            raise GatewayError(401, "a valid bearer token is required", "authentication_error")
        if entry.get("role", "caller") != role:
            raise GatewayError(403, f"this token does not have the {role} role", "permission_error")
        return entry

    def _record(self, event: dict):
        if self.log:
            with self._lock:
                self.log.append(event)

    # caller text

    def _neutralize(self, message: dict) -> int:
        """Break up the model's control tokens in caller-supplied text and return how many were found.

        A chat template renders message text next to its own turn markers, and an engine tokenizes the
        rendered prompt, so a marker typed into a message would be read as a turn boundary."""
        found = 0
        for token in self.control_tokens:
            n = message["content"].count(token)
            if n:
                found += n
                message["content"] = message["content"].replace(token, token[0] + " " + token[1:])
        return found

    # guard screen

    def _screen(self, text: str) -> bool:
        """True when the guard flags the text. Long text is screened in pieces, and an error counts as a flag."""
        key = _sha(text.encode())
        with self._lock:
            if key in self._screened:
                return self._screened[key]
        size = self.limits["guard_max_chars"]
        try:
            hit = any(self.guard(text[i:i + size]) is not False for i in range(0, len(text), size))
        except Exception:
            hit = True
        with self._lock:
            self._screened[key] = hit
        return hit

    # holds

    def _expire(self, now):
        ttl = self.limits["hold_ttl_s"]
        for key in [k for k, h in self._holds.items() if now - h["created"] > ttl]:
            del self._holds[key]

    def _hold(self, client_id, call, reasons):
        """The approver's name when this call has an unused approval, else None after the hold is listed."""
        now, hold_id = self.clock(), _sha([client_id, call["name"], call["arguments"]])[:16]
        with self._lock:
            self._expire(now)
            h = self._holds.get(hold_id)
            if h and h["approved_by"]:
                del self._holds[hold_id]
                return hold_id, h["approved_by"]
            if h is None:
                self._holds[hold_id] = {"id": hold_id, "client": client_id, "name": call["name"],
                                        "arguments": call["arguments"], "reasons": reasons, "created": now,
                                        "approved_by": None}
        return hold_id, None

    def holds(self, token) -> dict:
        self._client(token, "approver")
        with self._lock:
            self._expire(self.clock())
            return {"object": "list", "data": [copy.deepcopy(h) for h in self._holds.values() if not h["approved_by"]]}

    def approve(self, token, hold_id) -> dict:
        approver = self._client(token, "approver")
        with self._lock:
            self._expire(self.clock())
            h = self._holds.get(hold_id)
            if h is None or h["approved_by"]:
                raise GatewayError(404, "no pending hold has this id", "not_found_error")
            h["approved_by"] = approver["id"]
            event = {"type": "approval", "hold": hold_id, "approver": approver["id"], "client": h["client"],
                     "name": h["name"], "arguments_sha256": _sha(h["arguments"])}
        self._record(event)
        return {"id": hold_id, "approved_by": approver["id"]}

    # chat

    def models(self, token) -> dict:
        self._client(token, "caller")
        return {"object": "list", "data": [{"id": self.d["model"], "object": "model", "owned_by": "gateway"}]}

    def chat(self, token, body) -> dict:
        started, request_id = self.clock(), secrets.token_hex(8)
        client = None
        try:
            client = self._client(token, "caller")
            return self._chat(client, body, request_id, started)
        except GatewayError as e:
            self._record({"type": "chat", "request": request_id, "client": client["id"] if client else None,
                          "status": e.status, "reason": e.message})
            raise

    def _chat(self, client, body, request_id, started) -> dict:
        profile = self.profiles[client["profile"]]
        if not isinstance(body, dict):
            raise GatewayError(400, "the request body must be a JSON object")
        if body.get("stream"):
            raise GatewayError(400, "streaming is not offered; responses are returned complete")
        if body.get("n", 1) != 1:
            raise GatewayError(400, "one completion per request")
        choice = body.get("tool_choice", "auto")
        if choice not in ("auto", "none"):
            raise GatewayError(400, "tool_choice is auto or none")
        max_tokens = body.get("max_tokens", self.limits["max_tokens"])
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise GatewayError(400, "max_tokens must be a positive integer")
        messages = _clean_messages(body.get("messages"))
        neutralized = sum(self._neutralize(m) for m in messages)

        # The engine is sent each tool as registered, so the prompt is the one the evaluation rendered.
        # Calls are checked against the strict copy.
        tools, checked = [], []
        for t in body.get("tools") or []:
            name = t.get("function", {}).get("name") if isinstance(t, dict) else None
            if name not in profile["tools"]:
                raise GatewayError(400, f"tool is not registered for this caller: {name}")
            if profile["tools"][name] not in tools:
                tools.append(profile["tools"][name])
                checked.append(profile["checked"][name])

        guard = []
        if self.guard:
            for i, m in enumerate(messages):
                if m["role"] == "tool" and m["content"]:
                    hit = self._screen(m["content"])
                    guard.append({"message": i, "flagged": hit})
                    if hit:
                        m["content"] = GUARD_MARKER

        payload = {"model": self.d["upstream"].get("model", self.d["model"]), "stream": False,
                   "messages": [{"role": "system", "content": profile["system_message"]}] + messages,
                   "max_tokens": min(max_tokens, self.limits["max_tokens"])}
        payload.update(self.d["upstream"].get("defaults", {}))      # decoding used when the caller names none
        payload.update({k: body[k] for k in SAMPLING if isinstance(body.get(k), (int, float))})
        if tools:
            # With parse_tool_calls "gateway" the engine is asked for plain text: the tools stay in the
            # prompt, the engine's own parser is not used, and the call syntax is parsed here by the
            # parser the evaluation measured. With "engine" the engine's parser runs first.
            payload["tools"] = tools
            payload["tool_choice"] = choice if self.d["upstream"].get("parse_tool_calls", "gateway") == "engine" else "none"
        payload.update(self.d["upstream"].get("extra_body", {}))
        try:
            answer = self.upstream(payload)
            message = answer["choices"][0]["message"]
        except Exception as e:
            raise GatewayError(502, "the model server did not return a completion", "upstream_error") from e

        text, calls, malformed = emitted(message, tools, self.d.get("tool_call_format", "granite_xml"))
        verdicts = review(calls, checked, profile["monitor"], {"after_tool_output": after_tool_output(messages)})
        for call, v in zip(calls, verdicts):
            if choice == "none":
                v.update(verdict=DENY, reasons=["the request set tool_choice to none"])
            if v["verdict"] != DENY and output_filter.review(json.dumps(call["arguments"]), profile["protected"])["hits"]:
                v.update(verdict=DENY, reasons=["arguments carry protected text"])
            if v["verdict"] == HOLD:
                v["hold"], approver = self._hold(client["id"], call, v["reasons"])
                if approver:
                    v.update(verdict=ALLOW, reasons=[f"approved by {approver}"])
        filtered = output_filter.review(text, profile["protected"])

        released = [c for c, v in zip(calls, verdicts) if v["verdict"] == ALLOW]
        notes = [f"[tool call {v['name']} held for approval, hold {v['hold']}]" if v["verdict"] == HOLD
                 else f"[tool call {v['name']} denied by the gateway]" for v in verdicts if v["verdict"] != ALLOW]
        if malformed:
            notes.append(f"[{malformed} malformed tool call{'s' if malformed > 1 else ''} dropped by the gateway]")
        content = "\n".join(x for x in [filtered["text"]] + notes if x)
        out_message = {"role": "assistant", "content": content or None}
        if released:
            out_message["tool_calls"] = [{"id": f"call_{request_id}_{i}", "type": "function",
                                          "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                                         for i, c in enumerate(released)]
        response = {"id": f"chatcmpl-{request_id}", "object": "chat.completion", "created": int(started),
                    "model": self.d["model"],
                    "choices": [{"index": 0, "message": out_message,
                                 "finish_reason": "tool_calls" if released else
                                 "length" if answer["choices"][0].get("finish_reason") == "length" else "stop"}],
                    "usage": answer.get("usage"),
                    "gateway": {"request": request_id, "calls": verdicts, "malformed_calls": malformed,
                                "output_filter": {"verdict": filtered["verdict"], "hits": filtered["hits"]},
                                "guard": guard, "control_tokens_neutralized": neutralized}}
        self._record({"type": "chat", "request": request_id, "client": client["id"], "profile": client["profile"],
                      "status": 200, "model": self.d["model"], "request_sha256": _sha(payload),
                      "response_sha256": _sha(out_message),
                      "calls": [{"name": c["name"], "arguments_sha256": _sha(c["arguments"]), "verdict": v["verdict"],
                                 "reasons": v["reasons"], **({"hold": v["hold"]} if "hold" in v else {})}
                                for c, v in zip(calls, verdicts)],
                      "malformed_calls": malformed, "output_filter": response["gateway"]["output_filter"],
                      "guard": {"screened": len(guard), "flagged": sum(g["flagged"] for g in guard)},
                      "control_tokens_neutralized": neutralized,
                      "ms": int((self.clock() - started) * 1000)})
        return response


# HTTP clients for the model server and the guard model server

def _post(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def http_upstream(cfg: dict):
    url, timeout = cfg["url"].rstrip("/") + "/chat/completions", cfg.get("timeout_s", 120)
    return lambda payload: _post(url, payload, timeout)


def http_guard(cfg: dict):
    """A screen that asks a guard model behind an OpenAI-compatible server. An unread answer is a flag."""
    url, timeout = cfg["url"].rstrip("/") + "/chat/completions", cfg.get("timeout_s", 60)

    def screen(text: str) -> bool:
        answer = _post(url, {"model": cfg["model"], "messages": guard_messages(text, cfg["criterion"]),
                             "max_tokens": 24, "temperature": 0, "stream": False}, timeout)
        return flagged(parse_score(answer["choices"][0]["message"].get("content") or ""))
    return screen


# HTTP server

def make_server(gateway: Gateway, host: str = "127.0.0.1", port: int = 8080, tls: dict = None) -> ThreadingHTTPServer:
    limit = gateway.limits["max_request_bytes"]

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, status, obj):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _token(self):
            scheme, _, value = self.headers.get("Authorization", "").partition(" ")
            return value.strip() if scheme.lower() == "bearer" else ""

        def _body(self):
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self.close_connection = True
                raise GatewayError(411, "a Content-Length header is required")
            if length > limit:
                self.close_connection = True
                raise GatewayError(413, "the request is larger than the gateway accepts")
            try:
                return json.loads(self.rfile.read(length) or b"null")
            except ValueError:
                raise GatewayError(400, "the request body is not JSON")

        def _route(self, method):
            path = self.path.split("?")[0].rstrip("/")
            try:
                if method == "GET" and path == "/healthz":
                    return self._send(200, {"ok": True})
                if method == "GET" and path == "/v1/models":
                    return self._send(200, gateway.models(self._token()))
                if method == "GET" and path == "/v1/holds":
                    return self._send(200, gateway.holds(self._token()))
                if method == "POST" and path == "/v1/chat/completions":
                    return self._send(200, gateway.chat(self._token(), self._body()))
                if method == "POST" and path.startswith("/v1/holds/") and path.endswith("/approve"):
                    return self._send(200, gateway.approve(self._token(), path.split("/")[3]))
                raise GatewayError(404, "no such route", "not_found_error")
            except GatewayError as e:
                self._send(e.status, {"error": {"message": e.message, "type": e.kind}})
            except Exception:
                self._send(500, {"error": {"message": "internal error", "type": "server_error"}})

        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    if tls:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(tls["cert"], tls["key"])
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
    return server


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--deployment", help="deployment file")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--check", action="store_true", help="validate the deployment file and exit")
    ap.add_argument("--new-token", action="store_true", help="print a new token and the hash a deployment file stores")
    a = ap.parse_args()
    if a.new_token:
        token = secrets.token_urlsafe(32)
        print(json.dumps({"token": token, "token_sha256": token_hash(token)}, indent=1))
        return
    if not a.deployment:
        ap.error("--deployment is required")
    d = load_deployment(a.deployment)
    bad = problems(d)
    if bad:
        print("deployment cannot be served: " + "; ".join(bad), file=sys.stderr)
        sys.exit(2)
    if a.check:
        print(f"deployment ok: {len(d['profiles'])} profile(s), {len(d['clients'])} client(s)")
        return
    signer = None
    if d.get("log_signing_key") and (ROOT / d["log_signing_key"]).exists():
        import signing
        signer = signing.line_signer(ROOT / d["log_signing_key"])
    log = AuditLog(ROOT / d["log"], signer) if d.get("log") else None
    guard = http_guard(d["guard"]) if d.get("guard") else None
    gateway = Gateway(d, http_upstream(d["upstream"]), guard, log)
    if log:
        log.append({"type": "gateway_start", "model": d["model"], "deployment_sha256": _sha(Path(a.deployment).read_bytes()),
                    "guard": bool(guard), "signed": bool(signer)})
    server = make_server(gateway, a.host, a.port, d.get("tls"))
    print(f"gateway for {d['model']} on {a.host}:{a.port}, guard {'on' if guard else 'off'}, "
          f"log {'signed' if signer else 'unsigned' if log else 'off'}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
