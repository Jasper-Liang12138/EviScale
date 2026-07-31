#!/usr/bin/env bash
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/work/bin/python}"
MODEL="${MODEL:-qwen/qwen3-vl-30b-a3b-instruct}"
INPUTS="${INPUTS:-$ROOT/stage3_inputs}"
OUTPUT="${OUTPUT:-$ROOT/runs/stage3_compare_v42}"
OLD_PARENT_PID="${OLD_PARENT_PID:-}"
CCEA_INFLIGHT_PID="${CCEA_INFLIGHT_PID:-}"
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

run_arm_full() {
  local arm="$1" run
  for run in "${RUNS[@]}"; do run_one full "$run" "$arm"; done
}

# Start both multi-agent arms immediately and independently.
run_arm_full chateval &
chateval_pid=$!
echo "$chateval_pid" > "$OUTPUT/chateval.pipeline.pid"
run_arm_full reconcile &
reconcile_pid=$!
echo "$reconcile_pid" > "$OUTPUT/reconcile.pipeline.pid"

# Preserve the already-billed in-flight CCEA request before resuming its pipeline.
if [[ -n "$CCEA_INFLIGHT_PID" ]]; then
  while kill -0 "$CCEA_INFLIGHT_PID" 2>/dev/null; do sleep 5; done
fi
if [[ -n "$OLD_PARENT_PID" ]]; then
  kill "$OLD_PARENT_PID" 2>/dev/null || true
fi
run_arm_full ccea &
ccea_pid=$!
echo "$ccea_pid" > "$OUTPUT/ccea.pipeline.pid"

wait "$ccea_pid"
wait "$chateval_pid"
wait "$reconcile_pid"

"$PYTHON_BIN" "$ROOT/analyze_stage3_compare.py" \
  --root "$OUTPUT" --inputs "$INPUTS" --gold "$INPUTS/gold.jsonl" \
  --runs run1,run2,run3 --arms ccea,chateval,reconcile
