# Evidence Duplication and Fusion

This experiment reproduces the paper ablation that duplicates a frozen
source-evidence pool by factors of `1`, `2`, and `4`, then compares:

- `fusion`: the standard equivalence-fusion planner runs before arbitration;
- `no_fusion`: every duplicated proposal remains a separate Atomic Evidence.

Candidate answers, source evidence text, option clauses, images, model, and
sampling configuration remain fixed. The experiment reruns fusion, independent
Clause Verification, programmatic decision logic, and any resulting
Contrastive or Strict decision. It does not rerun Source Admission or
Source-Isolated Rollouts.

## External Inputs

- a successful canonical EviScale trace containing frozen hypotheses;
- the matching Task2 manifest, image root, and representation cache;
- an OpenRouter credential available through the environment.

No trace, model response, image, dataset, credential, or generated report is
included in this directory.

## Run

From the repository root:

```bash
PYTHONPATH=. python \
  experiments/02_evidence_duplication_fusion/scripts/run_evidence_duplication_fusion.py \
  --manifest /path/to/task2-eval100.jsonl \
  --trace-in /path/to/frozen-source-trace.jsonl \
  --signature-cache /path/to/signatures.jsonl \
  --image-root /path/to/images \
  --out-dir /path/to/new-output
```

Use `--resume` only with the same trace, configuration, and output directory.

## Outputs

Each `x{1,2,4}/{fusion,no_fusion}` directory contains:

- `records.jsonl`;
- `trace.jsonl`;
- `failures.jsonl` when needed;
- `report.json`.

The root report records Accuracy, Candidate Coverage, Selection Regret,
Forced-choice rate, fusion fallback count, failures, model identity, and input
trace checksum for all six conditions.

Only report the formal ablation when every condition has `failure_count = 0`
and every Fusion condition has `fusion_fallback_count = 0`. Otherwise, rerun
the affected samples before aggregating the paper result.
