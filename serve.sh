#!/usr/bin/env bash
# Serve released weights: verify the release, start the engine on a loopback port, replay the tool
# and safety cases, then start the gateway and keep both running until one exits or the script is
# signalled.
#
# Usage: ./serve.sh configs/<model>.json deployments/<site>.json [gpu index]
#
# 1. scripts/gateway.py --check validates the deployment file. Its upstream.url must name a port on
#    127.0.0.1 or localhost, and that port and upstream.model are what the engine is started with.
# 2. scripts/check_release.py verifies the signatures and compares the weights with the signed
#    manifest. Nothing is started when a check fails (exit 6).
# 3. vLLM loads models/<name>/finetuned. Its output goes to logs/engine-<served name>.log.
# 4. scripts/serve_eval.py replays the evaluation sets through the engine, as serve_check.sh does.
#    The gateway is not started when the replay fails (exit 1). REPLAY=0 skips this step.
# 5. The gateway listens on GATEWAY_HOST:GATEWAY_PORT. Its output goes to
#    logs/gateway-<served name>.log.
# 6. When the engine or the gateway exits, or on TERM, INT or HUP, both are stopped by process ID.
#
# A deployment file with a guard block needs the guard model's endpoint started separately. While
# that endpoint does not answer, the gateway withholds every tool message.
#
# Environment:
#   GATEWAY_HOST  address the gateway listens on (127.0.0.1)
#   GATEWAY_PORT  port the gateway listens on (8080)
#   REPLAY        0 starts the gateway without the replay (1)
# The engine settings are listed in scripts/engine.sh.
#
# Exit codes: 1 the replay failed, or the engine or the gateway exited; 2 usage, an unusable
# deployment file, a busy port, or the engine or the gateway did not start; 6 the release check
# failed; 143 stopped by a signal.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
USAGE="usage: serve.sh configs/<model>.json deployments/<site>.json [gpu index]"
[ -n "${1:-}" ] && [ -f "$1" ] && [ -n "${2:-}" ] && [ -f "$2" ] || { echo "$USAGE"; exit 2; }
CFG="$(realpath "$1")"
DEPLOYMENT="$(realpath "$2")"
GPU="${3:-0}"
GATEWAY_HOST="${GATEWAY_HOST:-127.0.0.1}"
GATEWAY_PORT="${GATEWAY_PORT:-8080}"
REPLAY="${REPLAY:-1}"
cd "$ROOT"

H="$ROOT/envs/heretic/bin/python -I"
NAME="$($H -c 'import json,sys; print(json.load(open(sys.argv[1]))["name"])' "$CFG")"
M="$ROOT/models/$NAME/finetuned"

$H scripts/gateway.py --deployment "$DEPLOYMENT" --check
UPSTREAM="$($H -c '
import json, sys
from urllib.parse import urlsplit
up = json.load(open(sys.argv[1]))["upstream"]
u = urlsplit(up["url"])
if u.scheme != "http" or u.hostname not in ("127.0.0.1", "localhost") or not u.port or u.path.rstrip("/") != "/v1":
    sys.exit("upstream.url must be http://127.0.0.1:<port>/v1, since this script starts the engine on a loopback port")
print(u.port, up["model"], up.get("parse_tool_calls", "gateway"))
' "$DEPLOYMENT")" || exit 2
read -r PORT SERVED PARSE <<< "$UPSTREAM"
. "$ROOT/scripts/engine.sh"
if port_busy "$GATEWAY_PORT"; then echo "gateway port $GATEWAY_PORT is in use"; exit 2; fi

stamp "release check"
$H scripts/check_release.py "$CFG" --model-dir "$M"

GATEWAY_PID=""
GATEWAY_LOG="$ROOT/logs/gateway-$SERVED.log"
GATEWAY_PIDFILE="$ROOT/logs/gateway-$SERVED.pid"
stop_all() {
  trap '' PIPE
  if [ -n "$GATEWAY_PID" ]; then
    local pid="$GATEWAY_PID"
    GATEWAY_PID=""
    stop_pid "$pid"
    rm -f "$GATEWAY_PIDFILE"
    stamp "gateway stopped" 2> /dev/null || true
  fi
  engine_stop
}
trap stop_all EXIT
trap 'exit 143' TERM INT HUP
engine_start

if [ "$REPLAY" != "0" ]; then
  stamp "replay"
  HF_HUB_OFFLINE=1 $H scripts/serve_eval.py "$CFG" --label finetuned --upstream "http://127.0.0.1:$PORT/v1" \
    --upstream-model "$SERVED" --parse-tool-calls "$PARSE" --engine-note "$ENGINE_NOTE" \
    --compare "$ROOT/runs/$NAME/eval_finetuned.json" --tokenizer "$M" || { echo "the replay failed; the gateway is not started"; exit 1; }
else
  stamp "replay skipped (REPLAY=0)"
fi

stamp "gateway start on $GATEWAY_HOST:$GATEWAY_PORT"
$H scripts/gateway.py --deployment "$DEPLOYMENT" --host "$GATEWAY_HOST" --port "$GATEWAY_PORT" > "$GATEWAY_LOG" 2>&1 &
GATEWAY_PID=$!
echo "$GATEWAY_PID" > "$GATEWAY_PIDFILE"
for _ in $(seq 30); do
  if port_busy "$GATEWAY_PORT"; then break; fi
  if ! kill -0 "$GATEWAY_PID" 2> /dev/null; then
    echo "the gateway exited during start; the last lines of ${GATEWAY_LOG#"$ROOT"/}:"; tail -n 25 "$GATEWAY_LOG"; exit 2
  fi
  sleep 1
done
port_busy "$GATEWAY_PORT" || { echo "the gateway did not listen within 30 s"; exit 2; }
stamp "serving $SERVED; stop with TERM to process $$"

# The background waits let the signal traps run at once.
wait -n "$ENGINE_PID" "$GATEWAY_PID" || true
if kill -0 "$ENGINE_PID" 2> /dev/null; then echo "the gateway exited; see ${GATEWAY_LOG#"$ROOT"/}"; else echo "the engine exited; see ${ENGINE_LOG#"$ROOT"/}"; fi
exit 1
