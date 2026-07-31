# EviScale Five-Method Reproduction Package

This directory contains the frozen experiment harness used to reproduce the
PCB-Bench CQ comparison across four vision-language models, five inference
methods, and five matched seeds.

## Frozen experiment matrix

| Dimension | Values |
|---|---|
| Models | Qwen3-VL 30B-A3B, Qwen3-VL 8B, GPT-5-nano, Gemini-2.5-Flash-Lite |
| Methods | Graph of Thoughts, Self-Refine, RankedVotingSC, Debate-or-Vote, EviScale |
| Seeds | 213, 313, 413, 613, 713 |
| Evaluation set | 100 locked PCB-Bench CQ questions |
| Total | 100 seed-level jobs |

The four baseline adapters live entirely in this directory. EviScale is run
through the frozen core implementation in the repository root because it also
requires the matching Skill Bank and representation cache. The release wrapper
keeps that execution path explicit and does not substitute a simplified
algorithm.

## What is included

- portable experiment and model configuration;
- frozen prompts, parsers, call graphs, and sampling parameters;
- one-job execution with provenance, usage accounting, and safe resume;
- strict dataset and matrix validation;
- matched-seed aggregation;
- offline tests that do not call a paid model endpoint;
- source provenance, licensing, and third-party notices.

The PCB-Bench dataset, images, API credentials, Skill Bank artifacts, caches,
and generated experiment outputs are intentionally not distributed.

## Start here

Read [docs/RUNNING_GUIDE.md](docs/RUNNING_GUIDE.md). Before any paid call, run:

```bash
python scripts/validate_environment.py --root .
python scripts/validate_dataset.py \
  --dataset examples/smoke_input.example.json \
  --image-root examples \
  --allow-synthetic
python scripts/plan_experiments.py --root .
python -m pytest tests -q
```

These commands validate the software and the 100-job plan without performing
model inference.

## Supplementary experiment

[All-Evidence One-Shot with Evidence Admission](supplementary/all_evidence_one_shot_ea/README.md)
is provided as a separately labeled Qwen3-VL 235B Thinking experiment for
seeds `213`, `313`, `413`, `613`, and `713`. It consumes the matching EviScale
EA traces and is not part of the primary four-model, five-method, 100-job
matrix above.

## Scientific safeguards

`configs/experiments.yaml` is the frozen public protocol. Method behavior is
implemented in `eviscale_repro/methods/`. Do not change prompts, sampling
settings, parsers, ballot counts, debate rounds, refinement rounds, candidate
counts, or EviScale core settings when reproducing the paper results. Any such
change defines a new experiment and should use a new configuration digest and
output directory.

See:

- [Method details](docs/METHOD_DETAILS.md)
- [Reproducibility contract](docs/REPRODUCIBILITY.md)
- [Result format](docs/RESULT_FORMAT.md)
- [Source manifest](docs/SOURCE_MANIFEST.json)
