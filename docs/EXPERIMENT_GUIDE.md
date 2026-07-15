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

---

# 实验指南（中文）

## 核心框架实验

只有在研究 EA、SHG 或 CCEA 时才修改 `pcb_aha/` 下的文件。实验应从 release tag 创建个人 worktree，并在 development YAML 配置中记录本次修改所验证的研究假设。

## Skill Builder 实验

在 `skill_builders/<task>/<name>/` 下新增独立 package，实现 `SkillBankBuilder`、完成注册并添加契约测试。不得为了适配某个特定 Builder 而修改 EA、SHG 或 CCEA。

## 运行分区

- `smoke`：使用 5–20 个样本验证 prompt 和基础设施。
- `development`：探索性实验；如需重新运行，必须创建新的 run ID，不能覆盖既有结果。
- `staging`：完整运行、等待晋升为正式结果的候选实验。
- `formal`：通过验证后晋升的不可变正式实验。

每个正式实验必须记录源码 commit、tag、工作树清洁状态、配置哈希、manifest 哈希、Skill Bank 哈希、模型、执行命令、运行环境、报告和 trace。
