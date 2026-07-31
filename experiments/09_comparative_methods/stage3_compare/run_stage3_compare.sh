#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/work/bin/python}"
PHASE=all
RUNS=run1,run2,run3
ARMS=ccea,chateval,reconcile
MODEL=qwen/qwen3-vl-30b-a3b-instruct
RESUME=0
INPUTS="$ROOT/stage3_inputs"
OUTPUT="$ROOT/runs/stage3_compare_v42"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase) PHASE="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --arms) ARMS="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --inputs) INPUTS="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

set -a
source /work/home/pcbcite_vlm/secrets/openrouter.env
set +a

prepare() {
  "$PYTHON_BIN" "$ROOT/prepare_stage3_inputs.py" --output "$INPUTS"
}

run_pilot() {
  local run arm extra=()
  IFS=',' read -r -a run_array <<< "$RUNS"
  IFS=',' read -r -a arm_array <<< "$ARMS"
  for run in "${run_array[@]}"; do
    for arm in "${arm_array[@]}"; do
      extra=()
      [[ "$RESUME" == 1 ]] && extra+=(--resume)
      "$PYTHON_BIN" "$ROOT/run_stage3_arm.py" \
        --arm "$arm" --input "$INPUTS/$run.jsonl" --gold "$INPUTS/gold.jsonl" \
        --sample-ids "$INPUTS/pilot_$run.txt" --output "$OUTPUT/pilot/$run/$arm" \
        --model "$MODEL" "${extra[@]}"
    done
  done
}

run_smoke() {
  local arm extra=()
  IFS=',' read -r -a arm_array <<< "$ARMS"
  for arm in "${arm_array[@]}"; do
    extra=()
    [[ "$RESUME" == 1 ]] && extra+=(--resume)
    "$PYTHON_BIN" "$ROOT/run_stage3_arm.py" \
      --arm "$arm" --input "$INPUTS/run1.jsonl" --gold "$INPUTS/gold.jsonl" \
      --sample-ids "$INPUTS/smoke.txt" --output "$OUTPUT/smoke/run1/$arm" \
      --model "$MODEL" "${extra[@]}"
  done
}

pilot_gate() {
  "$PYTHON_BIN" - "$OUTPUT" "$RUNS" "$ARMS" <<'PY'
import json, pathlib, sys
root, runs, arms = pathlib.Path(sys.argv[1]), sys.argv[2].split(','), sys.argv[3].split(',')
errors=[]
for run in runs:
    for arm in arms:
        p=root/'pilot'/run/arm/'report.json'
        if not p.exists(): errors.append(f'missing {p}'); continue
        r=json.load(open(p))
        if r['completed'] != r['expected'] or r['failures'] or r['candidate_lock_violations']:
            errors.append(f'{run}/{arm}: {r}')
if errors: raise SystemExit('PILOT GATE FAILED\n'+'\n'.join(errors))
print('PILOT GATE PASSED')
PY
}

run_full() {
  local run arm extra=()
  IFS=',' read -r -a run_array <<< "$RUNS"
  IFS=',' read -r -a arm_array <<< "$ARMS"
  for run in "${run_array[@]}"; do
    for arm in "${arm_array[@]}"; do
      extra=()
      [[ "$RESUME" == 1 ]] && extra+=(--resume)
      "$PYTHON_BIN" "$ROOT/run_stage3_arm.py" \
        --arm "$arm" --input "$INPUTS/$run.jsonl" --gold "$INPUTS/gold.jsonl" \
        --seed-trace "$OUTPUT/pilot/$run/$arm/trace.jsonl" --output "$OUTPUT/full/$run/$arm" \
        --model "$MODEL" "${extra[@]}"
    done
  done
}

analyze() {
  "$PYTHON_BIN" "$ROOT/analyze_stage3_compare.py" \
    --root "$OUTPUT" --inputs "$INPUTS" --gold "$INPUTS/gold.jsonl" \
    --runs "$RUNS" --arms "$ARMS"
}

case "$PHASE" in
  prepare) prepare ;;
  smoke) prepare; run_smoke ;;
  pilot) prepare; run_pilot; pilot_gate ;;
  full) prepare; pilot_gate; run_full; analyze ;;
  analyze) analyze ;;
  all) prepare; run_pilot; pilot_gate; run_full; analyze ;;
  *) echo "invalid --phase: $PHASE" >&2; exit 2 ;;
esac
