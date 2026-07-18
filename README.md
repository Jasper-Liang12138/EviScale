# PCB-AHA

PCB-AHA is a three-stage, source-fair framework for auditable PCB reasoning:

1. **Experience Admission (EA)** decides which retrieved cases and skills may enter reasoning.
2. **Source-Separated Hypothesis Generation (SHG)** generates one locked hypothesis from each source.
3. **Cross-Candidate Evidence Adjudication (CCEA)** verifies shared current-image evidence and adjudicates only among proposed answers.

This release contains AHA/CCEA v4.2. Skill Bank construction is task-specific and lives under `skill_builders/`; it is not part of the core adjudication algorithm.

## Start Here

```bash
python -m unittest discover -s tests -p 'test_*.py'
python scripts/aha/check_environment.py --config configs/smoke/task2_ccea_v42_smoke5.yaml
python scripts/aha/run_experiment.py --config configs/smoke/task2_ccea_v42_smoke5.yaml
```

Build the reference Task2 v4.2 Bank with:

```bash
python scripts/aha/build_skill_bank.py \
  --builder task2.v42 \
  --config configs/development/task2_bank_v42.yaml
```

Runs are written outside the source tree under `/work/home/PCB_AHA/artifacts/staging`. Promote a completed run only after validation:

```bash
python scripts/aha/validate_run.py \
  --run-dir /work/home/PCB_AHA/artifacts/staging/<run_id> \
  --promote
```

See `docs/ARCHITECTURE.md`, `docs/EXPERIMENT_GUIDE.md`, and `docs/REPOSITORY_LAYOUT.md` before changing experiments.
