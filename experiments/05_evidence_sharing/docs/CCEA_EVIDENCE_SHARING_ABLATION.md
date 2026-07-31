# Evidence-Sharing Ablation

This ablation compares three candidate-closed decision conditions using one
common source trace:

1. **Answer-only**: select from anonymous source answers without evidence.
2. **Private Evidence**: adjudicate each source candidate using only that
   source's evidence.
3. **Shared Atomic Evidence**: adjudicate candidates with the fused evidence
   pool.

## Required Inputs

- task manifest and image root;
- completed EviScale source trace;
- output directory outside the repository;
- model credential file for conditions that invoke a verifier.

The runner validates that all conditions use the same sample set and candidate
set before reporting comparisons. Gold labels are used only by the reporter.

## Run One Seed

```bash
PYTHONPATH=. python experiments/05_evidence_sharing/scripts/analysis/run_ccea_evidence_sharing.py \
  --manifest <manifest.jsonl> \
  --trace-in <source-trace.jsonl> \
  --image-root <image-root> \
  --out-dir <output-dir> \
  --env-file <model-env-file> \
  --seed <seed>
```

## Repeated Seeds and Report

```bash
PYTHONPATH=. python experiments/05_evidence_sharing/scripts/analysis/run_ccea_evidence_sharing_seeds.py --help
PYTHONPATH=. python experiments/05_evidence_sharing/scripts/analysis/report_ccea_evidence_sharing.py --help
PYTHONPATH=. python experiments/05_evidence_sharing/scripts/analysis/report_ccea_evidence_sharing_seeds.py --help
```

All generated traces, verifier caches, plots, and reports belong under the
chosen external output directory and are intentionally ignored by Git.
