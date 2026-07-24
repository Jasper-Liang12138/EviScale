#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="$ROOT/configs/formal/task2_aha_core_v6_eval100.yaml"
OUTPUT="$ROOT/dist/repro/pcb-aha-704cc11-repro.tar.gz"
DATASET_LICENSE="${1:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ -z "$DATASET_LICENSE" ]]; then
  echo "Usage: $0 /path/to/dataset-license-or-redistribution-permission" >&2
  exit 2
fi

"$PYTHON_BIN" "$ROOT/scripts/repro/bundle.py" build \
  --repo-root "$ROOT" \
  --config "$CONFIG" \
  --output "$OUTPUT" \
  --dataset-license "$DATASET_LICENSE" \
  --acknowledge-data-rights

echo
echo "Release assets:"
echo "  $OUTPUT"
echo "  $OUTPUT.sha256"
