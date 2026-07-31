# EviScale Core Mechanism Analyses

This module contains the paper analyses for local versus shared evidence,
evidence usage, source voting behavior, and paired uncertainty estimation.

## Inputs

The registry at `configs/analysis/formal_run_registry.yaml` declares every
external trace, manifest, configuration, and artifact location. Each registered
input must be complete, use one canonical sample set, and pass the integrity
checks implemented by the runners.

## Offline Analyses

```bash
PYTHONPATH=. python experiments/08_eviscale_core/scripts/analysis/run_eviscale_offline.py \
  --registry experiments/08_eviscale_core/configs/analysis/formal_run_registry.yaml \
  --out-dir <output-dir> \
  --task all
```

## Evidence-Control Analysis

Run the verifier-based analysis after the offline integrity checks pass:

```bash
PYTHONPATH=. python experiments/08_eviscale_core/scripts/analysis/run_eviscale_e02.py \
  --registry experiments/08_eviscale_core/configs/analysis/formal_run_registry.yaml \
  --out-dir <output-dir> \
  --env-file <model-env-file>
```

The runners reject incomplete inputs rather than silently changing the sample
denominator. Generated records, bootstrap arrays, cached calls, and reports are
external artifacts and are not versioned in this repository.
