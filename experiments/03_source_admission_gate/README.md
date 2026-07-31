# Source-Admission Gate Ablation

This experiment measures the route-level effect of Source Admission. It
compares:

- Raw route with the transfer audit gate;
- Raw route using the top retrieved experience without the gate;
- Skill route with the applicability and failure-boundary gate;
- Skill route using the top retrieved Skill cards without the gate.

The reported primary metric is route candidate accuracy over the complete
evaluation set. Coverage and active-only accuracy are reported separately.
This experiment does not run Candidate-Closed Arbitration and must not be
reported as final EviScale accuracy.

All non-gate settings remain fixed: dataset, image input, retrieval scoring,
retrieval limits, source prompt, model, output budget, and source seed. The
five matched seeds are defined in `configs/experiment.yaml`.

## External Inputs

- Task2 manifest and image root;
- matching representation cache;
- matching Skill Bank;
- an OpenRouter credential available through the environment.

No dataset, image, Skill Bank, model response, credential, or generated report
is included in this directory.

## Run

From the repository root:

```bash
PYTHONPATH=. python \
  experiments/03_source_admission_gate/scripts/run_source_admission_gate.py \
  --manifest /path/to/task2-eval100.jsonl \
  --skill-bank /path/to/skill-bank.json \
  --signature-cache /path/to/signatures.jsonl \
  --image-root /path/to/images \
  --out-dir /path/to/new-output
```

Use `--resume` only with the exact same inputs and configuration.

## Outputs

Each seed and condition contains:

- `records.jsonl` with admission diagnostics and the route hypothesis;
- `failures.jsonl` when needed;
- `report.json` with candidate accuracy, coverage, active accuracy, and calls.

The root report records the manifest checksum and all seed-level conditions.
