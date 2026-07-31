# EviScale Architecture

```text
ProblemInstance
  -> InferenceInput (gold removed)
  -> Parallel Source Admission
  -> Source Admission Barrier
  -> Parallel single-call Baseline / Raw / Skill Source-Isolated Rollouts
  -> Source Rollout Barrier
  -> Strict-Equivalence Fusion
  -> Independent Clause Auditing calls
  -> Programmatic Support Evaluation: AND/OR + Query Polarity + Bundle
  -> FULL / PARTIAL / INVALID / NEI
  -> Contrastive Resolution / Strict Forced Choice
  -> Audit-Constrained Regeneration only when all candidates are INVALID
```

The public stages are **Source-Gated Exploration**, **Shared Atomic Evidence Construction and Auditing**, and **Candidate-Closed Arbitration**. See [Public Terminology](TERMINOLOGY.md) for their definitions and compatibility mapping.

## Core Boundaries

`contracts.py` owns task-neutral evidence, clause, bundle, decision, and audit types. `grounded_evidence.py` validates source-grounded evidence. `evidence_fusion.py` executes strict-equivalence fusion. `stages/evidence_adjudication.py` validates clause verdicts and executes formal logic. `pipeline.py` coordinates stage barriers and remains fail-fast.

Task adapters own answer parsing, query polarity, clause parsing, special-option semantics, retrieval fields, and task prompts. Task2 alone depends on Stanza and Pillow.

## Runtime Boundary

```text
Pass 1: run every pending sample
Pass 2: rerun Pass-1 failures once
Report: rebuild from canonical successful trace rows
```

A successful retry supersedes an earlier skip. Formal promotion requires `COMPLETE`, zero final failures, clean provenance, and a report matching canonical trace results.

## 中文摘要

通用核心只处理来源隔离、证据契约、匿名融合、Clause 三值判断和程序化逻辑。A–E、E 特殊规则、PCB intent、Stanza 解析和 Task2 Skill 准入全部留在 Task2 adapter。Pipeline 保持异常透明；Runner 负责长实验续跑、跳过、二次重试和完整报告重建。
