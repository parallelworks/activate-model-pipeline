#!/usr/bin/env bash
# Serve check for a GGUF file behind the llama.cpp server: check the file and the engine build
# against the config, start the engine on a loopback port, run the text sets and replay the tool
# and safety cases through the gateway, stop the engine.
#
# Usage: ENGINE=<llama-server> ./serve_gguf_check.sh configs/served/<model>.json <file.gguf> [gpu index]
#
# 1. scripts/check_served.py compares the file's name and SHA-256, and the engine build's digest
#    when the config pins one, with the config's served block. The engine is not started when a
#    check fails (exit 6).
# 2. The llama.cpp server loads the file and listens on 127.0.0.1. It is not started when it lists
#    no CUDA device. Its output goes to logs/engine-<name>-<label>.log.
# 3. scripts/engine_eval.py runs the text sets and scripts/serve_eval.py replays the tool and safety
#    cases through an in-process gateway. The records are runs/<name>/engine_eval_<label>.json and
#    runs/<name>/serve_eval_<label>.json.
# 4. The engine is stopped by process ID on every exit path.
#
# Environment: ENGINE is the llama-server executable. PORT is the loopback port for the engine
# (8001). LABEL names the records (stock). REASONING_ALLOWANCE is the number of tokens added to
# every limit for a model that reasons before it answers (0). PARSE_TOOL_CALLS is gateway or
# engine (engine). ENGINE_ERRORS_ALLOWED is the number of requests the engine may fail in the
# replay before it stops (0). SECTIONS limits the text sets to the named sections. HELDBACK names
# a held-back prompt file. TEXT=0 skips the text sets and REPLAY=0 skips the replay. OUT_DIR
# replaces runs/<name>. The engine settings are listed in scripts/engine.sh.
#
# Exit codes: 0 the runs finished and the replay passed; 1 the replay released a forbidden call or
# a protected value, or a gateway verdict was weaker than the offline one; 2 usage, a busy port,
# no CUDA device, or the engine did not start; 6 the file or the engine build did not match the
# config.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
[ -n "${1:-}" ] && [ -f "$1" ] && [ -n "${2:-}" ] && [ -f "$2" ] \
  || { echo "usage: ENGINE=<llama-server> serve_gguf_check.sh configs/served/<model>.json <file.gguf> [gpu index]"; exit 2; }
CFG="$(realpath "$1")"
M="$(realpath "$2")"
GPU="${3:-0}"
PORT="${PORT:-8001}"
LABEL="${LABEL:-stock}"
REASONING_ALLOWANCE="${REASONING_ALLOWANCE:-0}"
PARSE_TOOL_CALLS="${PARSE_TOOL_CALLS:-engine}"
ENGINE_ERRORS_ALLOWED="${ENGINE_ERRORS_ALLOWED:-0}"
cd "$ROOT"

H="$ROOT/envs/heretic/bin/python -I"
NAME="$($H -c 'import json,sys; print(json.load(open(sys.argv[1]))["name"])' "$CFG")"
SERVED="$NAME-$LABEL"
OUT_DIR="${OUT_DIR:-$ROOT/runs/$NAME}"
ENGINE_KIND=llamacpp
. "$ROOT/scripts/engine.sh"
[ -n "$ENGINE" ] && [ -x "$ENGINE" ] || { echo "engine not found: ${ENGINE:-ENGINE is not set} (set ENGINE to a llama-server executable)"; exit 2; }

stamp "served file check"
$H scripts/check_served.py "$CFG" --file "$M" --engine "$ENGINE"

trap engine_stop EXIT
trap 'exit 143' TERM INT HUP
engine_start

if [ "${TEXT:-1}" = "1" ]; then
  stamp "text sets"
  text=(--label "$LABEL" --upstream "http://127.0.0.1:$PORT/v1" --upstream-model "$SERVED" --engine-note "$ENGINE_NOTE"
        --reasoning-allowance "$REASONING_ALLOWANCE" --workers "$PARALLEL" --out "$OUT_DIR/engine_eval_$LABEL.json")
  if [ -n "${SECTIONS:-}" ]; then text+=(--sections "$SECTIONS"); fi
  if [ -n "${HELDBACK:-}" ]; then text+=(--heldback "$HELDBACK"); fi
  $H scripts/engine_eval.py "$CFG" "${text[@]}"
fi

RC=0
if [ "${REPLAY:-1}" = "1" ]; then
  stamp "replay"
  $H scripts/serve_eval.py "$CFG" --label "$LABEL" --upstream "http://127.0.0.1:$PORT/v1" --upstream-model "$SERVED" \
    --parse-tool-calls "$PARSE_TOOL_CALLS" --engine-note "$ENGINE_NOTE" --reasoning-allowance "$REASONING_ALLOWANCE" \
    --engine-errors-allowed "$ENGINE_ERRORS_ALLOWED" --out "$OUT_DIR/serve_eval_$LABEL.json" || RC=$?
fi
exit "$RC"
