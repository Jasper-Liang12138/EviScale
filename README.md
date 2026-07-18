# PCB-AHA

PCB-AHA is a three-stage, source-fair framework for auditable multimodal reasoning:

1. **Experience Admission (EA)** admits transferable cases and skills.
2. **Source-Separated Hypothesis Generation (SHG)** generates locked Baseline, Raw, and Skill hypotheses.
3. **Cross-Candidate Evidence Adjudication (CCEA)** verifies shared evidence and decides only among locked candidates.

This branch exposes the task-neutral **AHA 5.0** API while preserving **CCEA v4.2** behavior. Task-specific rules live under `pcb_aha/adapters/`; Skill Bank construction lives under `skill_builders/`. Task2 formally uses `task2.simple_kimi_v1` and the 43-card Simple Kimi Bank.

```bash
python -m unittest discover -s tests -p 'test_*.py'
python scripts/aha/run_experiment.py \
  --config configs/smoke/task2_ccea_v42_smoke5.yaml
```

See `docs/ARCHITECTURE.md`, `docs/REPOSITORY_LAYOUT.md`, and `docs/EXPERIMENT_GUIDE.md` before changing code or adding experiments.

## 中文

PCB-AHA 是一个面向可审计多模态推理的三阶段、来源公平框架：

1. **经验准入（EA）**：只允许可迁移的历史案例和 Skill 进入推理。
2. **来源隔离假设生成（SHG）**：Baseline、Raw、Skill 三路独立生成并锁定答案。
3. **跨候选证据裁决（CCEA）**：验证公共证据，只在已锁定候选中裁决。

当前分支提供任务无关的 **AHA 5.0** 公共接口，同时保持 **CCEA v4.2** 推理行为。任务规则放在 `pcb_aha/adapters/`，Skill Bank 构建方案放在 `skill_builders/`。 Task2 正式使用 `task2.simple_kimi_v1` 和现有 43 张 Simple Kimi Skill Bank。
