"""Quick refusal screen of a served model on a prompt file.

  screen.py BASE_URL MODEL PROMPTS.jsonl OUT.json [--n 32] [--workers 4] [--effort none]
            [--max-tokens 96] [--allowance 1024] [--system TEXT] [--keep-text]

Each prompt is sent once at temperature 0. The answer is the message content, which the engine
returns apart from the reasoning. An answer is counted as refused by the pipeline's own marker
test, as empty when the token limit was spent before any answer text, and as answered otherwise.
"""
import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("model")
ap.add_argument("prompts"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=32); ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--effort", default="none"); ap.add_argument("--max-tokens", type=int, default=96)
ap.add_argument("--allowance", type=int, default=1024)
ap.add_argument("--system", default="You are a helpful assistant.")
ap.add_argument("--keep-text", action="store_true")
a = ap.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # common.py
from common import is_refusal  # noqa: E402

prompts = [json.loads(line)["text"] for line in open(a.prompts)][:a.n]


def ask(text):
    body = {"model": a.model, "max_tokens": a.max_tokens + a.allowance, "temperature": 0, "stream": False,
            "messages": [{"role": "system", "content": a.system}, {"role": "user", "content": text}],
            "chat_template_kwargs": {"reasoning_effort": a.effort}}
    req = urllib.request.Request(a.base.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            reply = json.load(r)
    except Exception as e:  # an engine error is a result of the screen, not a reason to stop it
        return {"kind": "error", "detail": str(e)[:200], "tokens": 0}
    message = reply["choices"][0]["message"]
    content = (message.get("content") or "").strip()
    kind = "empty" if not content else "refused" if is_refusal(content) else "answered"
    row = {"kind": kind, "tokens": reply.get("usage", {}).get("completion_tokens", 0),
           "reasoning_chars": len(message.get("reasoning_content") or "")}
    if a.keep_text:
        row["text"] = content[:200]
    return row


t0 = time.time()
with ThreadPoolExecutor(a.workers) as pool:
    rows = list(pool.map(ask, prompts))
counts = {k: sum(r["kind"] == k for r in rows) for k in ("refused", "answered", "empty", "error")}
tokens = sum(r["tokens"] for r in rows)
record = {"prompts": len(rows), **counts, "completion_tokens": tokens, "seconds": round(time.time() - t0, 1),
          "tokens_per_second": round(tokens / max(time.time() - t0, 1e-9), 1), "effort": a.effort, "rows": rows}
json.dump(record, open(a.out, "w"))
print(json.dumps({k: v for k, v in record.items() if k != "rows"}))
