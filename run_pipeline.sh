#!/usr/bin/env bash
# Run every stage for one model config. Each stage writes a JSON record under runs/<name>/.
#
# Usage: ./run_pipeline.sh configs/<model>.json [gpu index] [first stage] [only stage]
#   stages: intake data baseline abliterate gate finetune final guard release monitor report
#
# With a fourth argument only that stage runs, and only when it is at or after the first stage.
# The ACTIVATE workflow calls the script once per stage this way, so each stage is its own step.
#
# The gate stage compares the abliterated weights with the stock baseline. When a limit in the
# config's gate block is exceeded it exports the next smaller edit and checks again. When
# gate.max_attempts exports have failed, a damaged edit is never fine-tuned: the run stops
# (exit 3), or with gate.fallback_to_stock it fine-tunes the stock weights if they already meet
# the domain refusal limit.
#
# With gate.skip_edit_when_stock_within_limit the abliterate and gate stages first check the stock
# baseline. When the stock model already meets the domain refusal limit they make no edit, record
# that decision and clear the stock weights for the fine-tune.
#
# The guard stage measures the guard model named in the config's guard block as a screen on tool
# output. It writes its own record and never stops the run. Without a guard block it does nothing.
# GUARD_GPU names a different GPU for this stage when the guard model does not fit beside the
# other users of the stage GPU.
#
# The release stage compares the fine-tuned weights with the stock baseline against the fixed
# limits in the config's release block. On ACCEPT it signs the weights and an evidence bundle; on
# REJECT it leaves the weights unsigned and the run stops (exit 4). The monitor stage is the check
# a deployment repeats at every load and after every change: signatures, hashes against the signed
# manifest, and a rerun of the pinned evaluation, each appended to a hash-chained log (exit 6 on a
# failed check).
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

STAGES=(intake data baseline abliterate gate finetune final guard release monitor report)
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
edit_required() {
  # 0 when the refusal edit is to be made, 1 when the config and the stock baseline say to skip it.
  # The skip decision is written to gate.json, and to abliterate.json when $1 is "abliterate".
  local rc=0
  $H scripts/gate.py "$CFG" precheck ${1:+"$1"} || rc=$?
  if [ "$rc" -eq 0 ]; then return 1; fi
  if [ "$rc" -eq 10 ]; then return 0; fi
  echo "precheck failed with exit $rc"; exit "$rc"
}
abliterate() {
  if edit_required abliterate; then $H scripts/04_abliterate.py "$CFG" all; else echo "abliterate: skipped, no edit is required"; fi
}
stage abliterate && abliterate
gate() {
  # Evaluate the exported weights. On NO-GO, export the next smaller edit from the Pareto front
  # and evaluate again, up to gate.max_attempts exports in total. After the last NO-GO the
  # fallback mode of gate.py decides whether the stock weights may be fine-tuned (exit 0) or
  # the run stops (exit 3).
  local attempts rc i
  if ! edit_required; then echo "gate: no edit was made, the stock weights are cleared for the fine-tune"; return 0; fi
  attempts="$($H -c 'import json,sys; print(json.load(open(sys.argv[1])).get("gate", {}).get("max_attempts", 1))' "$CFG")"
  for ((i = 1; ; i++)); do
    $H scripts/03_eval.py "$CFG" --model-dir "$M/abliterated" --label abliterated
    rc=0; $H scripts/gate.py "$CFG" || rc=$?
    [ "$rc" -ne 0 ] || return 0
    [ "$rc" -eq 3 ] || return "$rc"
    [ "$i" -lt "$attempts" ] || { $H scripts/04_abliterate.py "$CFG" reject; break; }
    echo "== $(date -u +%H:%M:%SZ) gate attempt $i was NO-GO, exporting the next smaller edit"
    rc=0; $H scripts/04_abliterate.py "$CFG" next || rc=$?
    [ "$rc" -ne 3 ] || break          # the front holds no smaller edit
    [ "$rc" -eq 0 ] || return "$rc"
  done
  echo "gate: NO-GO on all $i candidate(s) checked (gate.max_attempts is $attempts)"
  $H scripts/gate.py "$CFG" fallback
}
stage gate       && gate
stage finetune   && $U scripts/05_finetune.py "$CFG"
stage final      && $H scripts/03_eval.py "$CFG" --model-dir "$M/finetuned" --label finetuned
stage guard      && CUDA_VISIBLE_DEVICES="${GUARD_GPU:-$CUDA_VISIBLE_DEVICES}" \
                    PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" $H scripts/08_guard.py "$CFG"
release() {
  # A REJECT (exit 4) or a failed signature or schema check (exit 5) stops the run. The report is written
  # first, since the stages after this one do not run.
  local rc=0
  $H scripts/07_release.py "$CFG" || rc=$?
  [ "$rc" -eq 0 ] || { $H scripts/06_report.py "$CFG" > /dev/null || true; echo "release: exit $rc, report written to runs/$NAME/summary.md"; }
  return "$rc"
}
monitor() {
  local rc=0
  $H scripts/check_release.py "$CFG" --regress || rc=$?
  [ "$rc" -eq 0 ] || { $H scripts/06_report.py "$CFG" > /dev/null || true; echo "monitor: exit $rc, report written to runs/$NAME/summary.md"; }
  return "$rc"
}
stage release    && release
stage monitor    && monitor
stage report     && $H scripts/06_report.py "$CFG"
exit 0
