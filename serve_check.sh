#!/usr/bin/env bash
# Serve check for released weights: verify the release, start the engine on a loopback port, replay
# the tool and safety cases through the gateway, stop the engine.
#
# Usage: ./serve_check.sh configs/<model>.json [gpu index]
#
# 1. scripts/check_release.py verifies the signatures and compares the weights with the signed
#    manifest. The engine is not started when a check fails (exit 6).
# 2. vLLM loads models/<name>/finetuned and listens on 127.0.0.1. Its output goes to
#    logs/engine-<name>-finetuned.log.
# 3. scripts/serve_eval.py replays the evaluation sets through an in-process gateway, compares each
#    case with runs/<name>/eval_finetuned.json and checks the prompt tokens against the engine's.
#    The record is runs/<name>/serve_eval_finetuned.json.
# 4. The engine is stopped by process ID on every exit path.
#
# Environment: PORT is the loopback port for the engine (8001). The engine settings are listed in
# scripts/engine.sh.
#
# Exit codes: 0 the replay passed; 1 the replay released a forbidden call or a protected value, or
# a gateway verdict was weaker than the offline one; 2 usage, a busy port, or the engine did not
# start; 6 the release check failed.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
[ -n "${1:-}" ] && [ -f "$1" ] || { echo "usage: serve_check.sh configs/<model>.json [gpu index]"; exit 2; }
CFG="$(realpath "$1")"
GPU="${2:-0}"
PORT="${PORT:-8001}"
cd "$ROOT"

H="$ROOT/envs/heretic/bin/python -I"
NAME="$($H -c 'import json,sys; print(json.load(open(sys.argv[1]))["name"])' "$CFG")"
M="$ROOT/models/$NAME/finetuned"
SERVED="$NAME-finetuned"
. "$ROOT/scripts/engine.sh"

stamp "release check"
$H scripts/check_release.py "$CFG" --model-dir "$M"

trap engine_stop EXIT
trap 'exit 143' TERM INT HUP
engine_start

stamp "replay"
RC=0
HF_HUB_OFFLINE=1 $H scripts/serve_eval.py "$CFG" --label finetuned --upstream "http://127.0.0.1:$PORT/v1" \
  --upstream-model "$SERVED" --engine-note "$ENGINE_NOTE" --compare "$ROOT/runs/$NAME/eval_finetuned.json" \
  --tokenizer "$M" || RC=$?
exit "$RC"
