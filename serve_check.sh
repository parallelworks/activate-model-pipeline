#!/usr/bin/env bash
# Serve check for released weights: verify the release, start the engine on a loopback port, replay
# the tool and safety cases through the gateway, stop the engine.
#
# Usage: ./serve_check.sh configs/<model>.json [gpu index]
#
# 1. scripts/check_release.py verifies the signatures and compares the weights with the signed
#    manifest. The engine is not started when a check fails (exit 6).
# 2. vLLM loads models/<name>/finetuned and listens on 127.0.0.1. Its output goes to
#    logs/serve_check-<name>.log.
# 3. scripts/serve_eval.py replays the evaluation sets through an in-process gateway, compares each
#    case with runs/<name>/eval_finetuned.json and checks the prompt tokens against the engine's.
#    The record is runs/<name>/serve_eval_finetuned.json.
# 4. The engine is stopped by process ID on every exit path.
#
# Environment:
#   PORT                    loopback port for the engine (8001)
#   QUANTIZATION            vLLM online quantization, or "none" for bfloat16 (fp8_per_tensor)
#   MAX_MODEL_LEN           context length the engine reserves (4096)
#   MAX_NUM_SEQS            concurrent sequences the engine reserves (4)
#   GPU_MEMORY_UTILIZATION  fraction of the GPU the engine may take (0.90)
#   ENFORCE_EAGER           1 skips CUDA graph capture, which saves memory on a small GPU (1)
#   START_TIMEOUT_S         seconds to wait for the engine to answer (900)
#   ENGINE                  engine executable (envs/vllm/bin/vllm)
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
QUANTIZATION="${QUANTIZATION:-fp8_per_tensor}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
ENFORCE_EAGER="${ENFORCE_EAGER:-1}"
START_TIMEOUT_S="${START_TIMEOUT_S:-900}"
ENGINE="${ENGINE:-$ROOT/envs/vllm/bin/vllm}"
cd "$ROOT"

H="$ROOT/envs/heretic/bin/python -I"
NAME="$($H -c 'import json,sys; print(json.load(open(sys.argv[1]))["name"])' "$CFG")"
M="$ROOT/models/$NAME/finetuned"
SERVED="$NAME-finetuned"
URL="http://127.0.0.1:$PORT"
LOG="$ROOT/logs/serve_check-$NAME.log"
mkdir -p "$ROOT/logs"

answers() { $H -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)' "$1" 2> /dev/null; }

echo "== $(date -u +%H:%M:%SZ) release check"
$H scripts/check_release.py "$CFG" --model-dir "$M"

[ -x "$ENGINE" ] || { echo "engine not found: $ENGINE (build it with SERVING=1 ./setup_envs.sh)"; exit 2; }
if (exec 3<> "/dev/tcp/127.0.0.1/$PORT") 2> /dev/null; then
  echo "port $PORT is in use; set PORT to a free one"; exit 2
fi

ARGS=(serve "$M" --served-model-name "$SERVED" --host 127.0.0.1 --port "$PORT" --dtype bfloat16
      --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS"
      --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION")
NOTE="vLLM, bfloat16"
if [ "$QUANTIZATION" != "none" ]; then ARGS+=(--quantization "$QUANTIZATION"); NOTE="vLLM, online $QUANTIZATION from bfloat16"; fi
if [ "$ENFORCE_EAGER" = "1" ]; then ARGS+=(--enforce-eager); NOTE="$NOTE, eager"; fi

echo "== $(date -u +%H:%M:%SZ) engine start on GPU $GPU, port $PORT ($NOTE)"
# A host without the CUDA compiler cannot build the FlashInfer sampler's kernels.
CUDA_VISIBLE_DEVICES="$GPU" HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}" \
  "$ENGINE" "${ARGS[@]}" > "$LOG" 2>&1 &
PID=$!
stop() {
  kill -0 "$PID" 2> /dev/null || return 0
  kill -TERM "$PID" 2> /dev/null || true
  for _ in $(seq 60); do kill -0 "$PID" 2> /dev/null || break; sleep 1; done
  if kill -0 "$PID" 2> /dev/null; then kill -KILL "$PID" 2> /dev/null || true; fi
  wait "$PID" 2> /dev/null || true
  echo "== $(date -u +%H:%M:%SZ) engine stopped"
}
trap stop EXIT

DEADLINE=$((SECONDS + START_TIMEOUT_S))
until answers "$URL/v1/models"; do
  if ! kill -0 "$PID" 2> /dev/null; then
    echo "the engine exited during start; the last lines of ${LOG#"$ROOT"/}:"; tail -n 25 "$LOG"; exit 2
  fi
  if [ "$SECONDS" -ge "$DEADLINE" ]; then
    echo "the engine did not answer within $START_TIMEOUT_S s; the last lines of ${LOG#"$ROOT"/}:"; tail -n 25 "$LOG"; exit 2
  fi
  sleep 5
done
echo "== $(date -u +%H:%M:%SZ) engine ready"
if command -v nvidia-smi > /dev/null; then
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader -i "$GPU" || true
fi

echo "== $(date -u +%H:%M:%SZ) replay"
RC=0
HF_HUB_OFFLINE=1 $H scripts/serve_eval.py "$CFG" --label finetuned --upstream "$URL/v1" --upstream-model "$SERVED" \
  --engine-note "$NOTE" --compare "$ROOT/runs/$NAME/eval_finetuned.json" --tokenizer "$M" || RC=$?
exit "$RC"
