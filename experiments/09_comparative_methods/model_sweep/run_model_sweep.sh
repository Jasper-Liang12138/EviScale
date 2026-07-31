#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/work/bin/python}"
PHASE=all
MODELS=available
METHODS=moa,self_refine
EVAL_LIMIT=100
MODEL_WORKERS=2
RESUME=0
BUDGET_USD=0
RUN_ROOT="$ROOT/runs/task2_eval100_model_sweep"
INPUT_ROOT="$ROOT/inputs"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase) PHASE="$2"; shift 2 ;;
    --models) MODELS="$2"; shift 2 ;;
    --methods) METHODS="$2"; shift 2 ;;
    --eval-limit) EVAL_LIMIT="$2"; shift 2 ;;
    --model-workers) MODEL_WORKERS="$2"; shift 2 ;;
    --budget-usd) BUDGET_USD="$2"; shift 2 ;;
    --run-root) RUN_ROOT="$2"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

set -a
source /work/home/pcbcite_vlm/secrets/openrouter.env
set +a

mkdir -p "$RUN_ROOT" "$INPUT_ROOT"
if [[ "$RESUME" == 0 ]]; then
  echo '{"spent_usd": 0.0}' > "$RUN_ROOT/budget.json"
fi
"$PYTHON_BIN" "$ROOT/preflight_models.py" --output "$RUN_ROOT/models_snapshot.json"
"$PYTHON_BIN" "$ROOT/prepare_eval100.py" --output "$INPUT_ROOT" --eval-limit "$EVAL_LIMIT"

common=(--models "$MODELS" --methods "$METHODS" --model-workers "$MODEL_WORKERS" \
  --input "$INPUT_ROOT/eval100.jsonl" --gold "$INPUT_ROOT/gold.jsonl" \
  --snapshot "$RUN_ROOT/models_snapshot.json" --budget-usd "$BUDGET_USD" \
  --budget-path "$RUN_ROOT/budget.json")
[[ "$RESUME" == 1 ]] && common+=(--resume)

run_smoke() {
  "$PYTHON_BIN" "$ROOT/orchestrate.py" --phase smoke --root "$RUN_ROOT/smoke" \
    --smoke-ids "$INPUT_ROOT/smoke_ids.txt" "${common[@]}"
}

run_full() {
  "$PYTHON_BIN" "$ROOT/orchestrate.py" --phase full --root "$RUN_ROOT/full" "${common[@]}"
  "$PYTHON_BIN" "$ROOT/aggregate_results.py" --root "$RUN_ROOT/full" \
    --output "$RUN_ROOT" --snapshot "$RUN_ROOT/models_snapshot.json" \
    --smoke-root "$RUN_ROOT/smoke" --methods "$METHODS"
}

case "$PHASE" in
  smoke) run_smoke ;;
  full) run_full ;;
  all) run_smoke; run_full ;;
  *) echo "invalid phase: $PHASE" >&2; exit 2 ;;
esac
