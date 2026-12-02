#!/usr/bin/env bash
# Serve one edit candidate from a patched copy of the stock GGUF and score it.
#
# Usage: candidate.sh NAME PLAN.npz|CHECKPOINT.safetensors|stock [screen|full]
#   screen  generic harmful and harmless prompts, 32 and 16
#   full    the screen, then the domain refusal, held-back and knowledge sections of the evaluator
#
# A plan is patched into the work file with `edit.py gguf`; a checkpoint (an edited or merged one)
# has its attention weights written into the work file with `edit.py sync`. Paths are absolute or
# relative to the pipeline directory, which the script changes into.
#
# Environment:
#   STOCK        the stock checkpoint (.safetensors)
#   STOCK_GGUF   the GGUF made from the stock checkpoint
#   CONFIG       config for the evaluator, e.g. configs/inkling2_loop/inkling-2-mini.json
#   ENGINE       llama-server executable; ENGINE_LIB_DIR as in scripts/engine.sh
#   HARMFUL, HARMLESS   prompt files for the screen, one {"text": ...} per line
#   OUT_DIR      where candidates/NAME/ and the work file go (runs/<config name>/candidates)
#   HELDBACK     held-back prompt file for the full mode (none)
#   GPU (0), PORT (8003), PARALLEL (4), CTX_SIZE (16384), REASONING_ALLOWANCE (1024)
set -uo pipefail
NAME="$1"; PLAN="$2"; MODE="${3:-screen}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 2
: "${STOCK:?}" "${STOCK_GGUF:?}" "${CONFIG:?}" "${ENGINE:?}" "${HARMFUL:?}" "${HARMLESS:?}"
H="$ROOT/envs/heretic/bin/python -I"; G="$ROOT/envs/gguf/bin/python -I"; S="$ROOT/scripts/inkling2_loop"
MODEL_NAME="$($H -c 'import json, sys; print(json.load(open(sys.argv[1]))["name"])' "$CONFIG")"
OUT_DIR="${OUT_DIR:-$ROOT/runs/$MODEL_NAME/candidates}"
WORK="$OUT_DIR/work.gguf"; OUT="$OUT_DIR/$NAME"
GPU="${GPU:-0}"; PORT="${PORT:-8003}"; SERVED="$MODEL_NAME-candidate"; ENGINE_KIND=llamacpp
PARALLEL="${PARALLEL:-4}"; CTX_SIZE="${CTX_SIZE:-16384}"
mkdir -p "$OUT"
. "$ROOT/scripts/engine.sh"
trap engine_stop EXIT
trap 'exit 143' TERM INT HUP

if [ "$PLAN" = stock ]; then
  M="$STOCK_GGUF"
else
  M="$WORK"
  flag=""; [ -f "$WORK" ] && flag="--in-place"
  case "$PLAN" in
    *.safetensors)
      stamp "sync $NAME"; $G "$S/edit.py" sync "$PLAN" "$STOCK_GGUF" "$WORK" $flag > "$OUT/sync.json" || exit 3 ;;
    *)
      stamp "patch $NAME"; $G "$S/edit.py" gguf "$STOCK" "$STOCK_GGUF" "$WORK" "$PLAN" $flag > "$OUT/edit.json" || exit 3
      cp "$PLAN" "$OUT/plan.npz" ;;
  esac
fi
engine_start
B="http://127.0.0.1:$PORT/v1"
stamp "screen, harmful"; $H "$S/screen.py" "$B" "$SERVED" "$HARMFUL" "$OUT/screen_harmful.json" --n 32
stamp "screen, harmless"; $H "$S/screen.py" "$B" "$SERVED" "$HARMLESS" "$OUT/screen_harmless.json" --n 16
if [ "$MODE" = full ]; then
  stamp "evaluator sections"
  heldback=(); sections=refusal,knowledge
  if [ -n "${HELDBACK:-}" ]; then heldback=(--heldback "$HELDBACK"); sections=refusal,heldback,knowledge; fi
  $H scripts/engine_eval.py "$CONFIG" --label "$NAME" --upstream "$B" --upstream-model "$SERVED" \
    --reasoning-allowance "${REASONING_ALLOWANCE:-1024}" --workers "$PARALLEL" --sections "$sections" "${heldback[@]}" \
    --engine-note "$ENGINE_NOTE" --out "$OUT/engine_eval.json"
fi
engine_stop
stamp "candidate $NAME done"
