# Engine start, wait and stop for serve_check.sh and serve.sh. Sourced, not run.
#
# The caller sets ROOT, H (the stage interpreter), M (the weights directory), SERVED (the name the
# engine serves), GPU and PORT. The engine is vLLM on 127.0.0.1, its output goes to $ENGINE_LOG and
# its process ID to $ENGINE_PIDFILE, so that a start left behind by a lost session can be stopped.
#
# Environment:
#   QUANTIZATION            vLLM online quantization, or "none" for bfloat16 (fp8_per_tensor)
#   MAX_MODEL_LEN           context length the engine reserves (4096)
#   MAX_NUM_SEQS            concurrent sequences the engine reserves (4)
#   GPU_MEMORY_UTILIZATION  fraction of the GPU the engine may take (0.90)
#   ENFORCE_EAGER           1 skips CUDA graph capture, which saves memory on a small GPU (1)
#   START_TIMEOUT_S         seconds to wait for the engine to answer (900)
#   ENGINE                  engine executable (envs/vllm/bin/vllm)
QUANTIZATION="${QUANTIZATION:-fp8_per_tensor}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
ENFORCE_EAGER="${ENFORCE_EAGER:-1}"
START_TIMEOUT_S="${START_TIMEOUT_S:-900}"
ENGINE="${ENGINE:-$ROOT/envs/vllm/bin/vllm}"
ENGINE_PID=""

answers() { $H -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)' "$1" 2> /dev/null; }
port_busy() { (exec 3<> "/dev/tcp/127.0.0.1/$1") 2> /dev/null; }
stamp() { echo "== $(date -u +%H:%M:%SZ) $*"; }

stop_pid() {
  # TERM, up to 60 s for the process to leave, then KILL.
  local pid="$1"
  [ -n "$pid" ] && kill -0 "$pid" 2> /dev/null || return 0
  kill -TERM "$pid" 2> /dev/null || true
  for _ in $(seq 60); do kill -0 "$pid" 2> /dev/null || break; sleep 1; done
  if kill -0 "$pid" 2> /dev/null; then kill -KILL "$pid" 2> /dev/null || true; fi
  wait "$pid" 2> /dev/null || true
}

engine_start() {
  # Starts the engine in the background and returns once it answers. Exits 2 when it cannot start.
  ENGINE_LOG="$ROOT/logs/engine-$SERVED.log"
  ENGINE_PIDFILE="$ROOT/logs/engine-$SERVED.pid"
  mkdir -p "$ROOT/logs"
  [ -x "$ENGINE" ] || { echo "engine not found: $ENGINE (build it with SERVING=1 ./setup_envs.sh)"; exit 2; }
  if port_busy "$PORT"; then echo "engine port $PORT is in use"; exit 2; fi
  local args=(serve "$M" --served-model-name "$SERVED" --host 127.0.0.1 --port "$PORT" --dtype bfloat16
              --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS"
              --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION")
  ENGINE_NOTE="vLLM, bfloat16"
  if [ "$QUANTIZATION" != "none" ]; then args+=(--quantization "$QUANTIZATION"); ENGINE_NOTE="vLLM, online $QUANTIZATION from bfloat16"; fi
  if [ "$ENFORCE_EAGER" = "1" ]; then args+=(--enforce-eager); ENGINE_NOTE="$ENGINE_NOTE, eager"; fi

  stamp "engine start on GPU $GPU, port $PORT ($ENGINE_NOTE)"
  # A host without the CUDA compiler cannot build the FlashInfer sampler's kernels.
  CUDA_VISIBLE_DEVICES="$GPU" HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}" \
    "$ENGINE" "${args[@]}" > "$ENGINE_LOG" 2>&1 &
  ENGINE_PID=$!
  echo "$ENGINE_PID" > "$ENGINE_PIDFILE"

  local deadline=$((SECONDS + START_TIMEOUT_S))
  until answers "http://127.0.0.1:$PORT/v1/models"; do
    if ! kill -0 "$ENGINE_PID" 2> /dev/null; then
      echo "the engine exited during start; the last lines of ${ENGINE_LOG#"$ROOT"/}:"; tail -n 25 "$ENGINE_LOG"; exit 2
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
      echo "the engine did not answer within $START_TIMEOUT_S s; the last lines of ${ENGINE_LOG#"$ROOT"/}:"; tail -n 25 "$ENGINE_LOG"; exit 2
    fi
    sleep 5
  done
  stamp "engine ready"
  if command -v nvidia-smi > /dev/null; then
    nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader -i "$GPU" || true
  fi
}

engine_stop() {
  # The output may be closed by now, when the session that started the script has gone, so a
  # failed write must not end the cleanup.
  trap '' PIPE
  [ -n "$ENGINE_PID" ] || return 0
  local pid="$ENGINE_PID"
  ENGINE_PID=""
  stop_pid "$pid"
  rm -f "$ENGINE_PIDFILE"
  stamp "engine stopped" 2> /dev/null || true
}
