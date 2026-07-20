# PCB-AHA Agent Guide

Treat this repository as the clean AHA 6.0 core, not as a scratch experiment directory.

## Invariants

- EA admits experience; it never answers.
- SHG keeps Baseline, Raw, and Skill isolated and locks each answer.
- CCEA cannot create a candidate outside non-empty SHG hypotheses.
- Source-Grounded SHG emits one locked answer plus answer-supporting grounded evidence.
- Core CCEA has no task-specific answer alphabet, special option, intent, PCB field, or Builder import.
- Task rules belong in `pcb_aha/adapters/<task>/`.
- Builder logic belongs in `skill_builders/<task>/<builder>/` and cannot be imported by `pcb_aha`.
- Experimental scripts belong outside the clean core or in an experiment worktree.
- Reports, traces, caches, credentials, and generated Banks never enter Git.

## Verification

Run the full offline suite, hardcoding scan, then Smoke5. Formal runs require a clean tagged commit and immutable artifact directory.

## 中文约束

- EA 只做准入，不回答问题。
- SHG 三路来源隔离，答案生成后锁定。
- CCEA 不能创造 Stage2 没有提出的候选。
- Source-Grounded SHG 每路只输出一个锁定答案及其来源锚定支持证据。
- 通用 core 不得包含 Task2 答案字母、特殊选项、五类 intent、PCB 字段或具体 Builder import。
- 任务规则放入 `pcb_aha/adapters/<task>/`；Skill 构建方案放入 `skill_builders/<task>/<builder>/`。
- 实验输出、缓存、密钥和生成 Bank 不进入 Git。
