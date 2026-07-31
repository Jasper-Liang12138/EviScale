# Repository Layout / 仓库目录说明

```text
eviscale/
  adapters/             task-specific semantics and source admission
  stages/               source rollouts and formal arbitration logic
  budgeting.py          input/output budget helpers
  grounded_evidence.py  source-grounded evidence validation
  evidence_fusion.py    strict-equivalence fusion
  evaluation_runner.py  two-pass sample execution
  run_state.py          canonical and legacy trace reading
skill_builders/         task-specific Bank builders
scripts/aha/            stable v6 CLIs
configs/                versioned smoke and formal configurations
tests/                  unit, architecture, and characterization tests
docs/                   architecture and operations documentation
experiments/            paper-facing experiment delivery suite
```

Exploratory code belongs in an experiment worktree. On the shared experiment server, generated artifacts go to `/work/home/PCB_AHA/artifacts/<tier>/<run_id>/`, caches go to `/work/home/PCB_AHA/cache/`, and datasets remain read-only.

The portable `704cc11` reproduction does not require those absolute server paths. It installs the minimal checked data closure under `repro_data/` and writes reproduced runs under `runs/`; both directories are generated locally and remain outside version control. See [Reproducing EviScale 704cc11](repro/REPRODUCING_704CC11.md).
