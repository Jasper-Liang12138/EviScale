#!/usr/bin/env bash
set -euo pipefail
CORE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$CORE"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/work/bin/python}"
export PYTHONDONTWRITEBYTECODE=1

"$PYTHON_BIN" experiment/validate_delivery.py

for module in \
  02_model_matrix \
  04_ccea_dual_axis \
  05_evidence_sharing \
  06_all_evidence_oneshot \
  07_source_heterogeneity \
  08_eviscale_core
do
  (
    cd "experiment/${module}"
    PYTHONPATH="${CORE}:." \
      "$PYTHON_BIN" -m pytest -q -p no:cacheprovider tests
  )
done

for comparison in model_sweep stage3_compare
do
  (
    cd "experiment/09_comparative_methods/${comparison}"
    PYTHONPATH="${CORE}:." \
      "$PYTHON_BIN" -m pytest -q -p no:cacheprovider tests
  )
done
