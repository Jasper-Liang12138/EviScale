#!/usr/bin/env bash
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/work/bin/python}"
MODEL="${MODEL:-qwen/qwen3-vl-30b-a3b-instruct}"
INPUTS="${INPUTS:-$ROOT/stage3_inputs}"
OUTPUT="${OUTPUT:-$ROOT/runs/stage3_compare_v42}"
RUNS=(run1 run2 run3)

set -a
source /work/home/pcbcite_vlm/secrets/openrouter.env
set +a

run_one() {
  local phase="$1" run="$2" arm="$3"
  local args=(
    --arm "$arm" --input "$INPUTS/$run.jsonl" --gold "$INPUTS/gold.jsonl"
    --output "$OUTPUT/$phase/$run/$arm" --model "$MODEL" --resume
  )
  if [[ "$phase" == pilot ]]; then
    args+=(--sample-ids "$INPUTS/pilot_$run.txt")
  else
    args+=(--seed-trace "$OUTPUT/pilot/$run/$arm/trace.jsonl")
  fi
  "$PYTHON_BIN" "$ROOT/run_stage3_arm.py" "${args[@]}" || {
    code=$?
    echo "NON_BLOCKING_DEFERRED phase=$phase run=$run arm=$arm exit=$code" >&2
  }
}

run_arm_all() {
  local arm="$1" run
  for run in "${RUNS[@]}"; do run_one pilot "$run" "$arm"; done
  for run in "${RUNS[@]}"; do run_one full "$run" "$arm"; done
}

"$PYTHON_BIN" "$ROOT/prepare_stage3_inputs.py" --output "$INPUTS"

# CCEA completes first. Deferred samples are recorded but do not stop later work.
run_arm_all ccea

# The two multi-agent methods then run concurrently; each preserves internal 3-agent parallelism.
run_arm_all chateval &
chateval_pid=$!
run_arm_all reconcile &
reconcile_pid=$!
wait "$chateval_pid"
wait "$reconcile_pid"

"$PYTHON_BIN" "$ROOT/analyze_stage3_compare.py" \
  --root "$OUTPUT" --inputs "$INPUTS" --gold "$INPUTS/gold.jsonl" \
  --runs run1,run2,run3 --arms ccea,chateval,reconcile
