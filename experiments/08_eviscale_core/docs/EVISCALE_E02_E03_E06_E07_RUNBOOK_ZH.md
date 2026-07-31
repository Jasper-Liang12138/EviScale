# EviScale E02 / E03 / E06 / E07 实验运行手册

## Material Passport

- Origin Mode: Experiment Execution
- Date: 2026-07-25
- Verification Status: UNVERIFIED
- Base Commit: `704cc114bfcb0b642290a0dc97f8dae9b00763f6`

## 1. 隔离边界

实验只在以下 worktree 中实现和运行：

```text
/work/home/PCB_AHA/worktrees/eviscale_core_experiments_704cc11
```

正式输出固定为：

```text
/work/home/PCB_AHA/artifacts/analysis/eviscale_core_e02_e03_e06_e07_v1
```

主方法、原始 trace 和已有 artifact 全部只读。实验不重跑 EA、SHG 或 Clause Parser。

## 2. 正式依赖

注册表：

```text
configs/analysis/formal_run_registry.yaml
```

注册表启用的每个运行必须通过：

- trace、config 和 manifest SHA256 校验；
- 100 个 canonical 成功样本校验；
- trace 与 manifest 的 `sample_id` 精确对齐；
- candidate、Clause、Evidence 和 gold 完整性校验。

Qwen3-VL-8B v3 仅有 91 个 canonical 成功样本，因此保留为禁用依赖。不得缩小分母，也不得用 30B 结果替代 8B。依赖补齐前：

- E03 `main_full_minus_direct_accuracy` 为 `WAITING_FOR_FORMAL_RUNS`；
- E07 为 `PARTIAL_WAITING_FORMAL_RUNS`，不得冻结进正文。

## 3. 运行顺序

项目 Python：

```bash
/root/miniconda3/envs/work/bin/python
```

### 3.1 离线完整性、E06、E07 和部分 E03

```bash
cd /work/home/PCB_AHA/worktrees/eviscale_core_experiments_704cc11
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
/root/miniconda3/envs/work/bin/python \
  scripts/analysis/run_eviscale_offline.py \
  --registry configs/analysis/formal_run_registry.yaml \
  --task all
```

此阶段不调用模型。E06 的历史 token 缺失项使用冻结的 `tiktoken:cl100k_base` 估算，并标记为 `tokenizer_estimated`。

### 3.2 E02 小样本预检

先从冻结 100 题中选择一个样本，只运行一个 verifier seed：

```bash
cd /work/home/PCB_AHA/worktrees/eviscale_core_experiments_704cc11
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
/root/miniconda3/envs/work/bin/python \
  scripts/analysis/run_eviscale_e02.py \
  --registry configs/analysis/formal_run_registry.yaml \
  --seed 13 \
  --sample-id task2-image-text-common-basic-component-recognition-334-multiple-choice-en-1
```

预检必须确认：

- Local/Shared candidate IDs 完全相同；
- 每个 Clause 的 Evidence item 数相同；
- 两臂完整文本 Prompt 落在同一 64-token band；
- Prompt 不含 gold、source 名称、原 Verdict 或 correctness；
- `q=0` 同时作用于两臂。

### 3.3 E02 正式运行

预检通过后再运行五个 verifier seed：

```bash
cd /work/home/PCB_AHA/worktrees/eviscale_core_experiments_704cc11
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
/root/miniconda3/envs/work/bin/python \
  scripts/analysis/run_eviscale_e02.py \
  --registry configs/analysis/formal_run_registry.yaml
```

Runner 支持续跑。第一次失败的样本会在第二遍重试；最终仍失败时状态为 `FAILED`，不得按较小分母汇总。

### 3.4 E02 后重新冻结 E06 和 E03

```bash
cd /work/home/PCB_AHA/worktrees/eviscale_core_experiments_704cc11
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
/root/miniconda3/envs/work/bin/python \
  scripts/analysis/run_eviscale_offline.py \
  --registry configs/analysis/formal_run_registry.yaml \
  --task all
```

## 4. 指标口径

### E02

```text
Coverage = I(gold ∈ Candidate Set)
Accuracy = I(final answer = gold)
Selection Regret = Coverage - Accuracy
CCRA = covered conflict 中 final answer 正确的比例
```

正文主比较：

```text
Regret(Quantity-Controlled Shared)
- Regret(Quantity-Controlled Local)
```

预期方向为负。

### E06

统计单位是一次实际 Clause Verifier logical call。每个条件按 token basis 分开报告：

```text
N / missing count / mean / median / P95
```

正文只使用未匹配 Local/Shared 的 mean evidence items 和 mean input tokens。

### E07

三个 slot 保留重复票。并列最高票为 tie；三个 slot 全空为 no-vote。正文分母固定为完整正式运行的全部 items。

### E03

六个 comparison IDs 使用同一组 10,000 次 bootstrap 题目索引。题目是唯一重采样单位；模型、seed 和 configuration 只在每个 draw 内等权聚合。

## 5. 关键产物

```text
registry/formal_run_registry.yaml
registry/canonical_record_manifest.jsonl
registry/data_integrity_report.json
e02_quantity_control/quantity_control_records.jsonl
e02_quantity_control/verifier_calls.jsonl
e02_quantity_control/quantity_control_summary.json
e06_evidence_usage/evidence_usage_records.jsonl
e06_evidence_usage/evidence_usage_summary.json
e07_majority_ties/majority_ties.jsonl
e07_majority_ties/majority_ties_summary.json
e03_paired_ci/paired_ci_results.json
e03_paired_ci/bootstrap_replicates.npz
report.md
run_status.json
```

## 6. 状态解释

- `COMPLETE`：该实验所有正式依赖和 100 题结果完整。
- `PARTIAL_WAITING_DEPENDENCIES`：已有结果可审计，但仍缺正式依赖。
- `WAITING_FOR_FORMAL_RUNS`：正式模型运行不足，不输出替代数字。
- `WAITING_FOR_E01`：Mixed 实验尚未交付。
- `FAILED`：存在最终模型调用失败，不允许 reduced denominator。
