# EviScale Agent Guide

Treat this repository as the clean EviScale implementation, not as a scratch experiment directory. Public terminology follows the root README and architecture documentation; internal API and configuration identifiers remain unchanged for compatibility.

## Invariants

- Source Admission admits experience; it never answers.
- Source-Isolated Rollouts keep Baseline, Raw, and Skill isolated and lock each answer.
- Candidate-Closed Arbitration cannot create a candidate outside non-empty source rollouts.
- Source-Isolated Rollouts emit one locked answer plus answer-supporting grounded evidence.
- The shared atomic evidence and candidate-closed arbitration implementation has no task-specific answer alphabet, special option, intent, PCB field, or Builder import.
- Task rules belong in `eviscale/adapters/<task>/`.
- Builder logic belongs in `skill_builders/<task>/<builder>/` and cannot be imported by `eviscale`.
- Experimental scripts belong outside the clean core or in an experiment worktree.
- Reports, traces, caches, credentials, and generated Banks never enter Git.

## Verification

Run the full offline suite, hardcoding scan, then Smoke5. Formal runs require a clean tagged commit and immutable artifact directory.

## 中文约束

- Source Admission 只做准入，不回答问题。
- Source-Isolated Rollouts 三路来源隔离，答案生成后锁定。
- Candidate-Closed Arbitration 不能创造来源 rollouts 没有提出的候选。
- 每路 Source-Isolated Rollout 只输出一个锁定答案及其来源锚定支持证据。
- 通用 core 不得包含 Task2 答案字母、特殊选项、五类 intent、PCB 字段或具体 Builder import。
- 任务规则放入 `eviscale/adapters/<task>/`；Skill 构建方案放入 `skill_builders/<task>/<builder>/`。
- 实验输出、缓存、密钥和生成 Bank 不进入 Git。
