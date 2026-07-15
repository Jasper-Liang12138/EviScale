# PCB-AHA Agent Guide

Treat this repository as the clean AHA v4.2 core, not as a scratch experiment directory.

## Invariants

- EA admits experience; it never answers the question.
- SHG keeps baseline, raw, and skill sources separated and locks each answer.
- CCEA cannot create an answer outside the non-empty SHG hypotheses.
- CCEA does not use source weights, baseline fallback, alphabetic tie-breaking, or historical accuracy.
- `pcb_aha` must not import a concrete task Skill Builder.
- Task-specific Bank construction belongs under `skill_builders/<task>/<builder>/`.
- Generated Banks, reports, traces, caches, and credentials never enter this repository.

## Change Workflow

Create a worktree from a release tag, add tests with the change, run the offline suite, then run a smoke configuration. Formal results must be produced from a clean tagged commit and promoted from staging by `validate_run.py`.

Historical pre-AHA and Skill v4.4/v4.5 code is read-only at `/work/home/PCB_AHA/archive/legacy_full_20260715/`.
