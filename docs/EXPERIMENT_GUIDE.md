# EviScale v6.0 Experiment Guide

## Configuration

Every run declares exact implementation versions:

```yaml
aha_version: v6.0
ccea_version: v5.0-source-grounded-clause-v1
```

These are internal compatibility keys. Public stages and metrics use the terminology in [Public Terminology](TERMINOLOGY.md).

Sampling, input budgets, token budgets, concurrency, audit rounds, and failure policy are YAML-configurable. Resolved configuration is immutable after run creation.

## Development Order

1. Run the complete offline suite.
2. Run the hardcoding scan in `test_architecture.py`.
3. Create a unique Smoke5 run id and run from Source-Gated Exploration.
4. Inspect `status.json`, `failures.jsonl`, and canonical metrics.
5. Run Eval100 only from a clean tagged commit.
6. Validate staging artifacts with `validate_run.py`.
7. Promote only `COMPLETE` runs.

## Failure Handling

Default behavior is `sample_error_policy: skip` with exactly two attempts. Remaining failures produce `COMPLETE_WITH_SKIPS`, which cannot be promoted.

Resume uses successful canonical trace rows as completed state. It reruns missing or failed samples and regenerates the report from the complete trace.

## Isolation

Do not modify core defaults for one experiment. Put variants in a new YAML configuration and immutable run directory. Never place secrets, generated Skill Banks, traces, reports, or caches in Git.

## Reproduction

For the pinned `704cc11` Eval100, use the published reproduction bundle and the exact commands in [Reproducing EviScale 704cc11](repro/REPRODUCING_704CC11.md). The reproduction entry point is `scripts/repro/reproduce_704cc11.sh`; it installs data under `repro_data/` and writes run outputs under `runs/` without requiring the original server directory layout.
