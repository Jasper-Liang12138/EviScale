#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/work/bin/python}"
set -a
source /work/home/pcbcite_vlm/secrets/openrouter.env
set +a
exec "$PYTHON_BIN" "$ROOT/run_stage3_model_sweep.py" --python-bin "$PYTHON_BIN" "$@"
