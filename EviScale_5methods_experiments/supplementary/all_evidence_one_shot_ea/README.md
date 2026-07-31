# All-Evidence One-Shot with Evidence Admission

This is a supplementary experiment package. It is intentionally separate from
the primary 100-job matrix in `configs/experiments.yaml`.

## Locked protocol

| Field | Value |
|---|---|
| Method | All-Evidence One-Shot with Evidence Admission (EA) |
| Model | `qwen/qwen3-vl-235b-a22b-thinking` |
| Requested route | `qwen/qwen3-vl-235b-a22b-thinking:floor` |
| Provider | Novita only; fallback disabled |
| Seeds | 213, 313, 413, 613, 713 |
| Evaluation | 100 matched PCB-Bench CQ samples per seed |
| Sampling | `temperature=0.0`, `top_p=1.0` |
| Output budget | `max_tokens=100` |
| Extra reasoning budget | `max_tokens=256`, `exclude=true` |

For each current question, the first-round Evidence Admission (EA) result is
read from the matching EviScale source trace. The one-shot request then exposes
the admitted raw memory, historical image assets, and Skills as optional
context, while the current image remains authoritative. It returns one strict
JSON answer object. No voting, candidate regeneration, or fallback provider is
introduced by this supplement.

## Required core checkout

The runner is a thin wrapper around the verified source implementation at core
commit `4f5469a37b7c889c9a9964dfc9daef7a37dbe3c4`. Use a checkout containing:

```text
scripts/aha/run_all_evidence_oneshot.py
pcb_aha/experiments/all_evidence_oneshot.py
```

The matching core also needs the normal PCB-Bench adapter, manifest, image root,
representation cache, and EviScale source trace/contract for each seed. These
private data artifacts are not distributed here.

## Configure and validate

Replace the `REPLACE_WITH_...` path values in all five YAML files with local
paths, then run:

```bash
python scripts/validate_configs.py
```

The validator checks the seeds, model, provider routing, sampling, reasoning
budget, and absence of credentials or machine-specific paths.

The release wrapper automatically starts a prompt-blind local transport
shaper. It forwards the core runner's request unchanged except for enforcing
the frozen `:floor` model route, reasoning budget, sampling fields, and
Novita-only provider route. It never logs authorization, prompts, or images.
Set `OPENROUTER_API_KEY` in the environment before a paid run. An optional
sanitized routing and usage log can be written with `--transport-audit PATH`.

## Run one seed

```bash
python scripts/run_all_evidence_one_shot_ea.py \
  --core-repo /path/to/all-evidence-core-checkout \
  --config configs/seeds/seed213.yaml
```

Add `--resume` only when the model, seed, source trace, source contract,
dataset, configuration, and output directory are unchanged.

## Run all five seeds

```bash
python scripts/run_all_evidence_one_shot_ea.py \
  --core-repo /path/to/all-evidence-core-checkout \
  --config-dir configs/seeds \
  --all-seeds
```

The wrapper runs the five configurations in seed order. It does not create
additional jobs or modify the frozen method implementation.
