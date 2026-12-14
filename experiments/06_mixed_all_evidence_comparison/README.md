# Mixed/All-Evidence Comparison

This directory reproduces the paper's Mixed/All-Evidence condition. It is one
method evaluated with four models and five matched seeds, for 20 jobs total.
It is not part of the eight-method implementation itself and is reported as a
separate comparison.

## Protocol

For each model and seed, the runner consumes the matching completed EviScale
trace and its source contract. It freezes first-round experience admission,
places admitted Raw memory and Skill material into one mixed context, and asks
the same model for one answer using the current image as final authority.

The comparison does not rerun admission, source-separated candidate generation,
evidence fusion, clause verification, or audit retry. This isolates the effect
of replacing the EviScale pipeline with a single Mixed/All-Evidence call.

## Matrix

| Dimension | Values |
|---|---|
| Models | Qwen3-VL 30B-A3B, Qwen3-VL 8B, GPT-5-nano, Gemini-2.5-Flash-Lite |
| Seeds | 213, 313, 413, 613, 713 |
| Method | Mixed/All-Evidence |
| Evaluation set | 100 locked PCB-Bench CQ questions |
| Total | 20 jobs |

The frozen matrix is in `configs/matrix.yaml`. Each job needs a matching source
trace and source contract produced by the same model, seed, and sample set.
Qwen3-VL-235B Thinking is not part of this experiment.

Validate the public matrix before preparing job configurations:

```bash
PYTHONPATH=. python experiments/06_mixed_all_evidence_comparison/scripts/validate_matrix.py
```

## Run one job

Copy `configs/development/task2_mixed_all_evidence_eval100.example.yaml`, replace
the external paths, model, provider, seed, and run ID, then run from the
repository root:

```bash
PYTHONPATH=. python experiments/06_mixed_all_evidence_comparison/scripts/runtime/run_mixed_all_evidence.py \
  --config /path/to/job.yaml
```

Use `--resume` only with the identical configuration and source artifacts.
The runner validates source-trace SHA-256, model, seed, sample IDs, availability
partition, and source-contract SHA-256 before any paid request.

## Run the complete matrix

Prepare one configuration per matrix cell in an external directory. Files must
use the following stable names:

```text
<model-key>-seed<seed>.yaml
```

For example, `qwen3_vl_30b_a3b-seed213.yaml` and
`gemini_2_5_flash_lite-seed713.yaml`. The directory must contain exactly the 20
files declared by `configs/matrix.yaml`; each file is checked against its model,
provider, base seed, and sampling seed before any job starts.

```bash
PYTHONPATH=. python experiments/06_mixed_all_evidence_comparison/scripts/run_matrix.py \
  --config-dir /path/to/mixed-all-evidence-job-configs
```

Add `--resume` to resume every job with its unchanged configuration and source
artifacts. Jobs run in deterministic model-then-seed order and stop if a job
runner returns an error.

## Frozen generation settings

```text
temperature = 0.0
top_p = 1.0
max_tokens = 100
retry_max_tokens = 300
input text budget = 12000
image max edge = 1536
```

Datasets, images, source traces, contracts, model outputs, credentials, caches,
and generated reports are external and must not be committed.
