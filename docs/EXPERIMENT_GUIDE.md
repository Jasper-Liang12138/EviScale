# AHA Core v6.0 Experiment Guide

## Configuration

Every run declares exact versions:

~~~yaml
aha_version: v6.0
ccea_version: v5.0-source-grounded-clause-v1
~~~

Sampling, input budgets, token budgets, concurrency, audit rounds, and failure policy are YAML-configurable. Resolved configuration is immutable after run creation.

## Development Order

1. Run the complete offline suite.
2. Run the hardcoding scan in test_architecture.py.
3. Create a unique Smoke5 run id and run from EA.
4. Inspect status.json, failures.jsonl, and canonical metrics.
5. Run Eval100 only from a clean tagged commit.
6. Validate staging artifacts with validate_run.py.
7. Promote only COMPLETE runs.

## Failure Handling

Default behavior is sample_error_policy: skip with exactly two attempts. Remaining failures produce COMPLETE_WITH_SKIPS, which cannot be promoted.

Resume uses successful canonical trace rows as completed state. It reruns missing or failed samples and regenerates the report from the complete trace.

## Isolation

Do not modify core defaults for one experiment. Put variants in a new YAML config and immutable run directory. Never place secrets, generated Skill Banks, traces, reports, or caches in Git.
