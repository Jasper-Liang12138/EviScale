#!/usr/bin/env bash
set -euo pipefail

ROOT=/work/home/EviScale/EviScale_core_method/experiment/07_source_heterogeneity
ART=/work/home/EviScale/artifacts/analysis/exp2_2a_source_heterogeneity_qwen30_seed213_713/fresh_abc_parallel_methods
CONFIG="$ROOT/configs/analysis/task2_exp2_2a_seed213_713.yaml"
PYTHON=/tmp/exp2_2a_704cc11_venv/bin/python

read_status() {
  local path=$1
  "$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status", "NOT_STARTED"))' "$path" 2>/dev/null || printf 'NOT_STARTED\n'
}

while true; do
  direct_status=$(read_status "$ART/methods/direct_repeat/status.json")
  prompt_status=$(read_status "$ART/methods/prompt_diverse/status.json")
  if [[ "$direct_status" == COMPLETE && "$prompt_status" == COMPLETE ]]; then
    break
  fi
  if [[ "$direct_status" == COMPLETE_WITH_FAILURES || "$prompt_status" == COMPLETE_WITH_FAILURES ]]; then
    printf 'generation incomplete: direct=%s prompt=%s\n' "$direct_status" "$prompt_status"
    exit 1
  fi
  sleep 60
done

cd "$ROOT"
PYTHONPATH=. "$PYTHON" scripts/analysis/rerun_exp2_2a_parallel_methods.py report \
  --config "$CONFIG"
PYTHONPATH=. "$PYTHON" scripts/analysis/report_exp2_2a_mechanism.py \
  --artifact-dir "$ART" \
  --source-trace /work/home/EviScale/artifacts/analysis/exp2_2a_seed213_713_inputs/seed213.trace.canonical.jsonl \
  --output-dir "$ART/statistics" \
  --seeds 213 313 413 613 713
printf 'COMPLETE\n'
