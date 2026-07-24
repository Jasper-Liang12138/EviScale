#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="$ROOT/configs/repro/task2_aha_core_v6_eval100_704cc11.yaml"
REFERENCE_COMMIT="704cc114bfcb0b642290a0dc97f8dae9b00763f6"
PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "$ROOT"

if [[ -f "$ROOT/.env" ]]; then
  set -a
  source "$ROOT/.env"
  set +a
fi

if git cat-file -e "$REFERENCE_COMMIT^{commit}" 2>/dev/null; then
  if ! git diff --quiet "$REFERENCE_COMMIT" -- pcb_aha skill_builders scripts/aha/run_experiment.py; then
    echo "Core method files differ from the recorded 704cc11 experiment." >&2
    exit 1
  fi
fi

"$PYTHON_BIN" scripts/repro/download_704cc11_bundle.py
"$PYTHON_BIN" scripts/aha/check_environment.py --config "$CONFIG" --strict
"$PYTHON_BIN" scripts/aha/run_experiment.py --config "$CONFIG" "$@"
