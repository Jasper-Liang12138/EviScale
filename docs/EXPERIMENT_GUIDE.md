# Experiment Guide

## Core Experiments

Change files under `pcb_aha/` only when testing EA, SHG, or CCEA. Start from a release tag in a personal worktree and record the changed hypothesis in a development YAML configuration.

## Skill Builder Experiments

Add a package under `skill_builders/<task>/<name>/`, implement `SkillBankBuilder`, register it, and add a contract test. Do not modify EA, SHG, or CCEA to accommodate one Builder.

## Run Tiers

- `smoke`: 5–20 samples for prompt and infrastructure validation.
- `development`: exploratory experiments; results may be overwritten only by creating a new run ID.
- `staging`: complete candidate formal runs.
- `formal`: immutable runs promoted after validation.

Every formal run records source commit, tag, clean-tree state, configuration hash, manifest hash, Bank hash, model, command, environment, report, and trace.
