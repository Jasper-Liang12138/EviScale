#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WAIT_PID="${WAIT_PID:-1531627}"
LOG="$ROOT/runs/task2_eval100_model_sweep/experiment.log"
mkdir -p "$(dirname "$LOG")"

while kill -0 "$WAIT_PID" 2>/dev/null; do
  echo "$(date '+%F %T') waiting_for_stage3_pid=$WAIT_PID"
  sleep 30
done

echo "$(date '+%F %T') stage3_finished_starting_model_sweep"
exec bash "$ROOT/run_model_sweep.sh" \
  --phase all --models available --methods moa,self_refine \
  --eval-limit 100 --model-workers 2 --resume
