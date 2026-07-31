# CCEA Evidence Sharing 消融实验

## 目标

使用 commit `704cc114bfcb0b642290a0dc97f8dae9b00763f6` 对应的 76% Eval100
冻结候选与证据，对比三种候选选择条件：

1. **Answer-only**：VLM 只读取三个匿名候选答案，按重复答案执行多数选择。
2. **Private Evidence**：每个来源只用自己的 Evidence 独立审计自己的候选，再由 Python
   执行 Clause 形式逻辑和来源中性决胜。
3. **Shared Atomic Evidence**：直接读取原实验完整 CCEA 结果，不产生新调用。

三种条件共享同一个冻结 Candidate Set，因此 Candidate Coverage 必须均为 `80/100`。

## 固定输入

```text
Source trace:
/work/home/PCB_AHA/artifacts/staging/
task2_aha_core_v6_eval100_704cc11/trace.jsonl

Trace SHA256:
9d2c00f2c7fac80e4ca2ddcc9ded05f10144a57bc39db74a755654f604cafeb0

Manifest:
/work/home/PCB_AHA/data/manifests/task2_seed13_170_50_50.jsonl

Manifest SHA256:
78d1e1d3435bdc3a58b771c84b9138bda00b2fd8e686f0afc6bf9041d6efe5dc
```

runner 会在发起任何模型调用前验证两个哈希、100 个唯一 sample、三路 hypothesis、
Evidence Proposal、Atomic Evidence 和缓存 Clause 的完整性。

## 模型参数

Answer-only 和 Private Evidence 使用完全相同的参数：

```text
model       = qwen/qwen3-vl-30b-a3b-instruct
temperature = 0
top_p       = 1.0
seed        = 13
max_tokens  = 1000
retry       = 4096
max_inflight= 4
```

## 隔离规则

- Answer-only Prompt 只有匿名候选 ID 与答案值，不含来源、证据、图片、题目、选项和 gold。
- Private Verifier 每次只看当前图片、一个匿名 Clause 和该来源私有 Evidence。
- Private Prompt 会删除来源、Fusion member 和原 Evidence ID，只保留证据文本、类型、
  grounding、Raw transfer 条件或 Skill applicability/failure boundary。
- gold 不由 runner 读取，只在 Reporter 中按 sample ID 关联。
- Private Evidence 不调用 Contrastive、Strict、EA、SHG 或 Fusion。
- Shared Atomic Evidence 不产生任何新模型调用。

## 运行

```bash
cd /work/home/PCB_AHA/worktrees/ccea_evidence_sharing_704cc11

nohup /root/miniconda3/envs/work/bin/python \
  scripts/analysis/run_ccea_evidence_sharing.py \
  > /work/home/PCB_AHA/artifacts/analysis/ccea_evidence_sharing_704cc11/run.log \
  2>&1 &
```

runner 支持断点续跑。已完成 condition 会跳过；成功模型响应按 request digest 缓存；
失败样本在 Pass 1 结束后自动重试一次。

## 监控

```bash
watch -n 10 'cd /work/home/PCB_AHA/worktrees/ccea_evidence_sharing_704cc11 && \
  /root/miniconda3/envs/work/bin/python \
  scripts/analysis/watch_ccea_evidence_sharing.py'
```

## 报告

```bash
cd /work/home/PCB_AHA/worktrees/ccea_evidence_sharing_704cc11

/root/miniconda3/envs/work/bin/python \
  scripts/analysis/report_ccea_evidence_sharing.py \
  --source-trace /work/home/PCB_AHA/artifacts/staging/task2_aha_core_v6_eval100_704cc11/trace.jsonl \
  --run-dir /work/home/PCB_AHA/artifacts/analysis/ccea_evidence_sharing_704cc11
```

Reporter 强制验证：

```text
三种条件 Coverage = 80/100
Shared Accuracy     = 76/100
Shared Regret       = 4/100
Shared 逐题答案与原 trace 差异 = 0
Accuracy = Coverage - Selection Regret
```

输出包含主结果、冲突样本结果、三组成对转移、paired bootstrap 95% CI、McNemar exact
test、逐题 case transition，以及 PNG/PDF 科研图。

## 五 Seed 重复实验

固定同一份三路候选、三路 Evidence、输入 trace 和图片，使用：

```text
seeds = 13, 37, 71, 101, 131
```

每个 seed 内同时启动 Answer-only、Private Evidence 和 Shared Atomic Evidence；
OpenRouter 客户端继续将最大在途请求限制为 4。seed 之间串行，防止五组实验叠加并发。

Shared 条件按本消融原定义直接读取冻结的 76% CCEA 结果，因此不受 seed 影响；
Answer-only 和 Private Evidence 按对应 seed 重新调用模型。其他模型参数保持不变。

```bash
nohup /root/miniconda3/envs/work/bin/python \
  scripts/analysis/run_ccea_evidence_sharing_seeds.py \
  > /work/home/PCB_AHA/artifacts/analysis/ccea_evidence_sharing_seed5_704cc11_v1/run.log \
  2>&1 &
```

监控：

```bash
watch -n 10 'cd /work/home/PCB_AHA/worktrees/ccea_evidence_sharing_704cc11 && \
  /root/miniconda3/envs/work/bin/python \
  scripts/analysis/watch_ccea_evidence_sharing_seeds.py'
```

聚合：

```bash
/root/miniconda3/envs/work/bin/python \
  scripts/analysis/report_ccea_evidence_sharing_seeds.py
```
