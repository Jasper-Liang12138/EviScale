# Result Format

Every baseline job is written below:

```text
outputs/<method_id>/<model_key>/seed<seed>/
├── run_manifest.json
├── predictions.jsonl
├── trace.jsonl
├── metrics.json
└── usage.json
```

EviScale writes its richer core artifacts under the `artifact_root`,
`artifact_tier`, and `run_id` specified in its YAML configuration.

## `run_manifest.json`

Contains the job ID, method ID, model ID, seed, dataset digest, configuration
digest, expected sample count, processed count, and terminal job state.

## `predictions.jsonl`

Contains one terminal record per sample:

```json
{
  "sample_id": "example-id",
  "state": "valid",
  "prediction": "B",
  "gold": "B",
  "correct": true,
  "method_id": "self_refine",
  "model_id": "openai/gpt-5-nano",
  "seed": 213,
  "raw_response": "...",
  "metadata": {}
}
```

Allowed terminal states are `valid`, `parse_failure`, and `skipped`.

## `trace.jsonl`

Contains one row per model call, including the sample ID, logical stage,
requested parameters, returned model identifier, provider usage, sanitized
response metadata, and parse status where applicable.

## `metrics.json`

Contains `processed`, `valid`, `skipped`, `parse_failure`, `correct`, and
`accuracy`. Formal aggregation requires `processed=100`.

## `usage.json`

Contains summed provider-reported prompt, completion, reasoning, and total
tokens. Missing provider usage is represented explicitly rather than estimated
from response text.

## Aggregate files

`scripts/aggregate_results.py` emits per-seed metrics and matched-seed
mean/sample-standard-deviation summaries as JSON. Aggregation rejects mixed
model, method, dataset, or configuration provenance.
