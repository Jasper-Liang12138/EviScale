#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/work/bin/python}"
RUN_ROOT="$ROOT/runs/task2_eval100_model_sweep"
MODELS="qwen/qwen3-vl-8b-instruct,qwen/qwen3-vl-235b-a22b-instruct,meta-llama/llama-4-maverick"

set -a
source /work/home/pcbcite_vlm/secrets/openrouter.env
set +a

"$PYTHON_BIN" "$ROOT/orchestrate.py" --phase full --root "$RUN_ROOT/full" \
  --models "$MODELS" --methods moa,self_refine --model-workers 2 --resume \
  --input "$ROOT/inputs/eval100.jsonl" --gold "$ROOT/inputs/gold.jsonl" \
  --snapshot "$RUN_ROOT/models_snapshot.json" --budget-usd 0 \
  --budget-path "$RUN_ROOT/budget.json"

"$PYTHON_BIN" "$ROOT/aggregate_results.py" --root "$RUN_ROOT/full" \
  --output "$RUN_ROOT" --snapshot "$RUN_ROOT/models_snapshot.json" \
  --smoke-root "$RUN_ROOT/smoke" --methods moa,self_refine
