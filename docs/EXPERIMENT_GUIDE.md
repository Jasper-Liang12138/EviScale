# Experiment Guide

## Core Experiments

Change `pcb_aha/stages/`, `prompting.py`, or `pipeline.py` only for task-neutral AHA method experiments. Add generic tests and Task2 characterization tests.

## Task Experiments

Put dataset codecs, answer semantics, admission rubrics, evidence dimensions, and task prompts under `pcb_aha/adapters/<task>/`. Register the adapter in `pcb_aha/adapters/registry.py`.

## Skill Builder Experiments

Add `skill_builders/<task>/<name>/` implementing `SkillBankBuilder`. Core code may consume `SkillBankArtifact` but may never import a concrete Builder.

## Run Tiers

- `smoke`: 5-20 samples for infrastructure validation.
- `development`: exploratory results.
- `staging`: complete candidate formal runs.
- `formal`: immutable validated runs.

## 中文

### 核心方法实验

只有研究任务无关的 EA、SHG、CCEA 方法时，才修改 `pcb_aha/stages/`、`prompting.py` 或 `pipeline.py`。必须同时增加通用测试和 Task2 行为刻画测试。

### 任务适配实验

数据读取、答案语义、准入 rubric、证据维度和任务 prompt 放在 `pcb_aha/adapters/<task>/`，并在 adapter registry 注册。

### Skill Builder 实验

新的 Skill 构建方法放在 `skill_builders/<task>/<name>/`。核心只能读取标准 `SkillBankArtifact`，禁止导入具体 Builder。

### 结果分层

`smoke` 用于 5-20 条基础设施验证；`development` 用于探索；`staging` 用于完整候选正式运行；`formal` 保存通过验证的不可变结果。
