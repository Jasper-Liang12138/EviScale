# 实验 2-2A：候选来源异质性对照

## 研究问题

固定每题三个候选，比较候选互补性来自哪里：

1. 相同 Direct prompt 的随机采样；
2. 不同 Direct 推理协议；
3. AHA 的 Baseline、Raw、Skill 信息来源异质性。

本实验只生成和统计候选，不运行 EA、Evidence Fusion、Clause Verifier 或最终 CCEA。AHA 方法直接复用 commit `704cc11` 对应的冻结 Eval100 候选。冻结实验的 Candidate Coverage 是 `80%`，最终 CCEA accuracy 是 `76%`。

## 三组方法

| 方法 | 候选 1 | 候选 2 | 候选 3 |
|---|---|---|---|
| A：重复 Direct | 冻结 Baseline，seed 13 | 同一 Baseline prompt，seed 37 | 同一 Baseline prompt，seed 71 |
| B：Prompt-Diverse Direct | 冻结 Baseline | Structural Verifier | Skeptical Counterfactual |
| C：AHA Sources | 冻结 Baseline | 冻结 Raw | 冻结 Skill |

新增在线调用只有 `D2`、`D3`、`P2`、`P3` 四路。每题四路并行；`D1/P1` 共用同一个冻结 Baseline，避免重复付费和额外采样扰动。

## 公平性设置

三组统一使用：

```text
model       = qwen/qwen3-vl-30b-a3b-instruct
temperature = 0.8
top_p       = 0.95
seeds       = 13 / 37 / 71
max_tokens  = 1000 / 1400 / 1600
total       = 4000 tokens per method
```

所有 Direct 路径只读取当前图片、问题和完整选项。Prompt 不包含 gold、Raw、Skill、历史案例或其他候选答案。在线结果仍使用 AHA v6.0 的 `Answer + Supporting Evidence` schema 和 Grounded Evidence 校验，但本实验只统计候选答案。

## 数据隔离

Runner 首先从原始 trace 冻结三路候选，并删除 gold：

```text
source trace
→ frozen_ours/frozen_candidates.jsonl
  仅保留 sample_id、三路答案、原行摘要
```

在线推理只读取 manifest 与无 gold 的冻结候选。Reporter 最后单独读取原 trace 中的 gold 计算指标。因此候选生成代码不能访问正确答案。

输入文件固定摘要：

```text
trace    9d2c00f2c7fac80e4ca2ddcc9ded05f10144a57bc39db74a755654f604cafeb0
manifest 78d1e1d3435bdc3a58b771c84b9138bda00b2fd8e686f0afc6bf9041d6efe5dc
```

## 指标

- Candidate Coverage：三路非 abstain 答案并集是否包含 gold；
- Unique-Correct Rate：仅一路正确时的样本比例，并按候选槽位拆分；
- Pairwise Error Correlation：把错误或 abstain 编码为 1，计算三路 Pearson/phi 相关；
- Answer Diversity：每题 `(非 abstain 唯一答案数 - 1) / 2`；
- 每路 accuracy、active accuracy、abstain；
- disagreement、平均唯一答案数和三路答案模式；
- Coverage paired bootstrap 95% CI；
- 三组 Coverage 的 exact McNemar 检验；
- token、成本、失败和重试统计。

## 运行

工作目录：

```bash
cd /work/home/PCB_AHA/worktrees/exp2_2a_source_heterogeneity_704cc11
```

先校验并冻结现有 76% 实验：

```bash
PYTHONPATH=. /tmp/exp2_2a_704cc11_venv/bin/python \
  scripts/analysis/exp2_2a_source_heterogeneity.py freeze \
  --config configs/analysis/task2_exp2_2a_source_heterogeneity.yaml
```

必须得到：

```text
Candidate Coverage = 80/100
CCEA accuracy       = 76/100
```

运行四路在线候选：

```bash
PYTHONPATH=. /tmp/exp2_2a_704cc11_venv/bin/python \
  scripts/analysis/exp2_2a_source_heterogeneity.py run \
  --config configs/analysis/task2_exp2_2a_source_heterogeneity.yaml
```

只重建报告：

```bash
PYTHONPATH=. /tmp/exp2_2a_704cc11_venv/bin/python \
  scripts/analysis/report_exp2_2a_source_heterogeneity.py \
  --config configs/analysis/task2_exp2_2a_source_heterogeneity.yaml
```

Runner 支持续跑：已完整落盘的样本不再调用模型，失败样本只重跑缺失槽位。最多执行两遍，仍失败时实验标记为 `COMPLETE_WITH_FAILURES`，不生成不同分母的正式主表。

## 输出

```text
/work/home/PCB_AHA/artifacts/analysis/exp2_2a_source_heterogeneity_704cc11/
├── status.json
├── frozen_ours/
├── generation/
├── direct_repeat/
├── prompt_diverse/
├── candidate_trace.jsonl
├── metrics.json
├── metrics.csv
└── report.md
```

原始 AHA Core 和 76% artifact 始终只读；实验代码只存在于独立 analysis worktree。
