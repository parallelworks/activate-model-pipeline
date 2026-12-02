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
#
# Run options come from the environment and are applied to the model config by
# scripts/run_options.py, which writes runs/<name>/run_config.json for the stages to read:
#   PIPELINE_EDIT=auto|always|never   make the refusal edit by the config's rule, always, or never
#   PIPELINE_HERETIC_TRIALS=N         trials of the Heretic search
#   PIPELINE_FINETUNE=on|off          off ends the run after the gate
#   PIPELINE_FINETUNE_STEPS=N         optimizer steps of the fine-tune
#   PIPELINE_HELDBACK_REFUSAL=FILE    held-back domain prompts, read by the baseline and final evaluations
#   PIPELINE_REUSE=none|edit|weights  keep the exported edit, or the edit and the fine-tuned weights, of an
#                                     earlier run in this directory and run the other stages on them
#
# With PIPELINE_REUSE=weights the gate checks the kept edit once. A NO-GO stops the run (exit 3), since the
# kept fine-tuned weights were made from that edit and a different edit would leave them out of date.
#
# In a directory assembled from a handoff kit (kit/KIT.json exists, see docs/handoff-kit.md) the run
# needs no network: the model and dataset libraries are set offline, the intake stage checks the
# files on disk against the signed file list of the kit, and the NVIDIA driver is compared with the
# version the kit names before the first stage (exit 2 when it is older).
#
# Each stage appends its start and its end, with the exit code, to runs/<name>/stages.jsonl, and the
# output of every stage is also appended to logs/pipeline_<name>.log. The run dashboard
# (scripts/dashboard.py) reads both. A fourth argument of "begin" or "end" marks the start or the end
# of a run in that file and runs no stage. A call without a fourth argument is a whole run and writes
# both marks itself.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
BASE_CFG="$(realpath "${1:?usage: run_pipeline.sh configs/<model>.json [gpu index] [first stage] [only stage]}")"
export CUDA_VISIBLE_DEVICES="${2:-0}"
START="${3:-intake}"
ONLY="${4:-}"
cd "$ROOT"
KIT=""
if [ -f "$ROOT/kit/KIT.json" ]; then
  KIT=1
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi

H="$ROOT/envs/heretic/bin/python -I"
U="$ROOT/envs/unsloth/bin/python"
NAME="$($H -c 'import json,sys; print(json.load(open(sys.argv[1]))["name"])' "$BASE_CFG")"
M="$ROOT/models/$NAME"

STAGES=(intake data baseline abliterate gate finetune final guard release monitor report)
declare -A IDX
for i in "${!STAGES[@]}"; do IDX[${STAGES[$i]}]=$i; done
for s in "$START" ${ONLY:+"$ONLY"}; do
  [ -n "${IDX[$s]:-}" ] || [ "$s" = "$ONLY" -a \( "$s" = begin -o "$s" = end \) ] || { echo "unknown stage '$s'; stages: ${STAGES[*]}"; exit 2; }
done

mkdir -p "$ROOT/logs" "$ROOT/runs/$NAME"
MARKS="$ROOT/runs/$NAME/stages.jsonl"
mark() {
  # mark <stage> <event> [exit code]: one line in the stage record of the run
  printf '{"stage": "%s", "event": "%s", "time": "%s"%s}\n' "$1" "$2" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${3:+, \"exit\": $3}" >> "$MARKS"
}
if [ "$ONLY" = end ]; then mark run end; exit 0; fi
CFG="$ROOT/runs/$NAME/run_config.json"
OPTIONS="$($H scripts/run_options.py "$BASE_CFG" "$CFG")"
SKIPPED="$(sed -n 1p <<< "$OPTIONS")"
REUSED="$(sed -n 2p <<< "$OPTIONS")"
kept() {
  # 0 when the output of stage $1 is on disk from an earlier run: the weights and the stage record.
  case "$1" in
    abliterate) [ -f "$M/abliterated/config.json" ] && grep -q '"chosen"' "$ROOT/runs/$NAME/abliterate.json" 2>/dev/null;;
    finetune)   [ -f "$M/finetuned/config.json" ] && [ -f "$ROOT/runs/$NAME/finetune.json" ];;
  esac
}
for s in $REUSED; do
  [ "${IDX[$s]}" -lt "${IDX[$START]}" ] || kept "$s" || {
    echo "PIPELINE_REUSE names the output of stage $s, and models/$NAME and runs/$NAME do not hold it" >&2; exit 2; }
done
begin() {
  printf '{"stage": "run", "event": "start", "time": "%s", "start_stage": "%s", "skipped": "%s", "reused": "%s"}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$START" "$SKIPPED" "$REUSED" >> "$MARKS"
  rm -f "$ROOT/runs/$NAME/eval_progress.json" "$ROOT/runs/$NAME/finetune_progress.json"
}
if [ "$ONLY" = begin ]; then begin; exit 0; fi
[ -n "$ONLY" ] || begin

CURRENT=""
TEE_PID=""
finish() {
  local rc=$?
  [ -z "$CURRENT" ] || mark "$CURRENT" end "$rc"
  [ -n "$ONLY" ] || mark run end
  # Let the log writer finish before the caller sees the exit.
  if [ -n "$TEE_PID" ]; then exec >&- 2>&-; wait "$TEE_PID" 2>/dev/null || true; fi
}
trap finish EXIT
if [ -n "$KIT" ] && { [ -z "$ONLY" ] || [ "$ONLY" = intake ]; }; then
  $H scripts/kit.py check-host "$ROOT" || exit 2
fi
stage() {
  [ "${IDX[$1]}" -ge "${IDX[$START]}" ] || { [ "$ONLY" != "$1" ] || echo "stage $1 skipped, the run starts at $START"; return 1; }
  [ -z "$ONLY" ] || [ "$ONLY" = "$1" ] || return 1
  case " $SKIPPED " in *" $1 "*) echo "stage $1 skipped by the run options"; mark "$1" skipped; return 1;; esac
  case " $REUSED " in *" $1 "*) echo "stage $1 not run, its output is kept from an earlier run"; mark "$1" reused; return 1;; esac
  [ -z "$CURRENT" ] || mark "$CURRENT" end 0
  CURRENT="$1"; mark "$1" start
  echo "== $(date -u +%H:%M:%SZ) stage $1"
}
# Stage output goes to the caller and to one log file per model, which the run dashboard tails.
exec > >(tee -a "$ROOT/logs/pipeline_$NAME.log") 2>&1
TEE_PID=$!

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
  local attempts rc i weights_kept
  case " $REUSED " in *" finetune "*) weights_kept=1;; *) weights_kept="";; esac
  cleared() {
    # With kept fine-tuned weights, the weights the gate cleared must be the ones that fine-tune started from.
    [ -n "$weights_kept" ] || return 0
    $H scripts/run_options.py kept-weights "$ROOT/runs/$NAME" "$M" || return 3
  }
  if ! edit_required; then echo "gate: no edit was made, the stock weights are cleared for the fine-tune"; cleared; return; fi
  attempts="$($H -c 'import json,sys; print(json.load(open(sys.argv[1])).get("gate", {}).get("max_attempts", 1))' "$CFG")"
  for ((i = 1; ; i++)); do
    # The held-back prompts are for the release decision, so this evaluation leaves them out.
    $H scripts/03_eval.py "$CFG" --model-dir "$M/abliterated" --label abliterated --skip-heldback
    rc=0; $H scripts/gate.py "$CFG" || rc=$?
    [ "$rc" -ne 0 ] || { cleared; return; }
    [ "$rc" -eq 3 ] || return "$rc"
    [ -z "$weights_kept" ] || { echo "gate: NO-GO on the kept edit. The kept fine-tuned weights were made from it, so the run stops"; return 3; }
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
