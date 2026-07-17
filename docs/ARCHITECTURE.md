# Structured PCB-AHA 5.0 Architecture

```text
ProblemInstance
      | project without gold
      v
InferenceInput
      |
      v
Experience Admission (EA)
      |
      v
Source-Separated Hypothesis Generation (SHG)
  Baseline | Raw | Skill
      |
      v
Cross-Candidate Evidence Adjudication (CCEA v4.2)
      |
      v
strict final candidate + audit trace
```

The generic core is organized by responsibility:

- `contracts.py`: task-neutral typed data.
- `ports.py`: adapters, stores, clients, and artifact ports.
- `retrieval.py`: named weighted similarity channels.
- `stages/`: EA, SHG, and CCEA pure stage logic.
- `prompting.py`: immutable source-fair role constraints plus adapter context.
- `pipeline.py`: dependency-injected three-stage orchestration.
- `runtime.py`: stores, cache namespace, and artifact composition.
- `adapters/`: dataset, admission, semantics, evidence, and task reporting rules.

Task2 owns PCB signatures, five intents, legacy clause parsing, A-E validation, the special E rule, and v4.2 Skill admission. None of these appear in generic stages.

## 中文

```text
ProblemInstance（可含标准答案，仅用于评估）
      | 投影并删除 gold
      v
InferenceInput（正式推理输入）
      |
      v
经验准入 EA
      |
      v
来源隔离假设生成 SHG
  Baseline | Raw | Skill
      |
      v
跨候选证据裁决 CCEA v4.2
      |
      v
严格最终候选 + 可审计 trace
```

通用核心按职责拆分：`contracts.py` 定义数据契约，`ports.py` 定义依赖接口，`stages/` 保存三阶段纯逻辑，`prompting.py` 固定来源公平约束，`pipeline.py` 负责依赖注入编排，`runtime.py` 负责缓存和 artifacts，`adapters/` 保存任务规则。

Task2 的 PCB 视觉签名、五类 intent、旧 clause parser、A-E 合法化、E 特殊规则和 v4.2 Skill 准入全部位于 Task2 adapter，不进入通用 Stage。
