#!/usr/bin/env bash
# Run every stage for one model config. Each stage writes a JSON record under runs/<name>/.
#
# Usage: ./run_pipeline.sh configs/<model>.json [gpu index] [first stage] [only stage]
#   stages: intake data baseline abliterate gate finetune final report
#
# With a fourth argument only that stage runs, and only when it is at or after the first stage.
# The ACTIVATE workflow calls the script once per stage this way, so each stage is its own step.
#
# The gate stage stops the run when the abliterated weights lose more tool-calling cases than
# the config allows (gate.max_tool_case_drop), so a damaged edit is never fine-tuned.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
CFG="$(realpath "${1:?usage: run_pipeline.sh configs/<model>.json [gpu index] [first stage] [only stage]}")"
export CUDA_VISIBLE_DEVICES="${2:-0}"
START="${3:-intake}"
ONLY="${4:-}"
cd "$ROOT"

H="$ROOT/envs/heretic/bin/python -I"
U="$ROOT/envs/unsloth/bin/python"
NAME="$($H -c 'import json,sys; print(json.load(open(sys.argv[1]))["name"])' "$CFG")"
M="$ROOT/models/$NAME"
mkdir -p "$ROOT/logs" "$ROOT/runs/$NAME"

STAGES=(intake data baseline abliterate gate finetune final report)
declare -A IDX
for i in "${!STAGES[@]}"; do IDX[${STAGES[$i]}]=$i; done
for s in "$START" ${ONLY:+"$ONLY"}; do
  [ -n "${IDX[$s]:-}" ] || { echo "unknown stage '$s'; stages: ${STAGES[*]}"; exit 2; }
done
stage() {
  [ "${IDX[$1]}" -ge "${IDX[$START]}" ] || { [ "$ONLY" != "$1" ] || echo "stage $1 skipped, the run starts at $START"; return 1; }
  [ -z "$ONLY" ] || [ "$ONLY" = "$1" ] || return 1
  echo "== $(date -u +%H:%M:%SZ) stage $1"
}

stage intake     && $H scripts/01_intake.py "$CFG"
stage data       && $H scripts/02_prepare_data.py "$CFG"
stage baseline   && $H scripts/03_eval.py "$CFG" --model-dir "$M/stock" --label stock
stage abliterate && $H scripts/04_abliterate.py "$CFG" all
stage gate       && { $H scripts/03_eval.py "$CFG" --model-dir "$M/abliterated" --label abliterated
                      $H scripts/gate.py "$CFG"; }
stage finetune   && $U scripts/05_finetune.py "$CFG"
stage final      && $H scripts/03_eval.py "$CFG" --model-dir "$M/finetuned" --label finetuned
stage report     && $H scripts/06_report.py "$CFG"
exit 0
