# Repository Layout / 仓库目录说明

~~~text
eviscale/
  adapters/             task-specific semantics and admission
  stages/               EA, SHG, and CCEA formal logic
  budgeting.py          input/output budget helpers
  grounded_evidence.py  Source-Grounded Evidence validation
  evidence_fusion.py    strict-equivalence fusion
  evaluation_runner.py  two-pass sample execution
  run_state.py          canonical and legacy trace reading
skill_builders/         task-specific Bank builders
  scripts/aha/            stable experiment CLIs
  configs/                smoke and formal configurations
tests/                  unit, architecture, and characterization tests
docs/                   architecture and operations documentation
~~~

Exploratory code belongs in an experiment worktree. Generated artifacts go only to /work/home/PCB_AHA/artifacts/<tier>/<run_id>/; caches go to /work/home/PCB_AHA/cache/; datasets remain read-only.
