#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REFERENCE_COMMIT="704cc114bfcb0b642290a0dc97f8dae9b00763f6"
PYTHON_BIN="${PYTHON_BIN:-python3}"

REFERENCE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/eviscale-704cc11.XXXXXX")"
cleanup() {
  rm -rf "$REFERENCE_DIR"
}
trap cleanup EXIT

git -C "$ROOT" archive "$REFERENCE_COMMIT" | tar -x -C "$REFERENCE_DIR"
CONFIG="$REFERENCE_DIR/configs/repro/task2_aha_core_v6_eval100_704cc11.yaml"
cd "$REFERENCE_DIR"

if [[ -f "$ROOT/.env" ]]; then
  set -a
  source "$ROOT/.env"
  set +a
fi

"$PYTHON_BIN" scripts/repro/download_704cc11_bundle.py
"$PYTHON_BIN" scripts/aha/check_environment.py --config "$CONFIG" --strict
"$PYTHON_BIN" scripts/aha/run_experiment.py --config "$CONFIG" "$@"
