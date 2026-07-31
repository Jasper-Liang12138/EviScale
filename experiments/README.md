# EviScale Experiment Suite

本目录保存论文与复现使用的实验 runner、reporter、配置、说明和专项测试。核心算法由仓库根目录的 `eviscale/` 提供；本目录不包含 artifact、trace、密钥、缓存或生成的 Skill Bank。

新命令使用 `experiments/`。`experiment/` 是兼容旧命令的符号链接，不应作为新的公开路径。

## 论文实验地图

| 目录 | 论文中支持的主张 | 状态 |
|---|---|---|
| `00_core_reproduction` | 正式交付 `704cc11` EviScale Eval100 复现 | 推荐 |
| `02_model_matrix` | EviScale 跨模型评估 | 推荐 |
| `03_direct_baselines` | 直接推理基线 | Direct 推荐；其余历史 |
| `04_ccea_dual_axis` | Candidate-Source Scaling 与 Arbitration-Evidence Scaling | 推荐 |
| `05_evidence_sharing` | Shared Atomic Auditing 的证据共享消融 | 推荐 |
| `06_all_evidence_oneshot` | 共享证据一次性仲裁对照 | 推荐 |
| `07_source_heterogeneity` | Source-Gated Exploration 的来源异质性 | 推荐 |
| `08_eviscale_core` | EviScale 核心机制分析 | 推荐 |
| `09_comparative_methods` | 外部比较方法与固定候选的仲裁对照 | 推荐对照 |
| `01_source_grounded_ccea_history` | 方法演进材料 | 仅历史追溯 |
| `99_archive` | 已替代的诊断和回归实验 | 仅历史追溯 |

## 快速检查

```bash
cd /work/home/PCB_AHA/AHA_core_method
python experiments/validate_delivery.py
bash experiments/run_offline_checks.sh
```

## 核心 Eval100

```bash
bash experiments/run_704cc11.sh
```

## EviScale 五模型矩阵

```bash
PYTHONPATH=.:experiments/02_model_matrix python experiments/02_model_matrix/scripts/aha/run_eval100_model_matrix.py --proxy-url http://127.0.0.1:17897 --max-parallel 5
```

监控：

```bash
watch -n 10 'cd /work/home/PCB_AHA/AHA_core_method && PYTHONPATH=.:experiments/02_model_matrix python experiments/02_model_matrix/scripts/aha/watch_eval100_model_matrix.py'
```

## 朴素 Direct 六模型

```bash
python experiments/03_direct_baselines/scripts/aha/run_plain_eval100_models.py --manifest /work/home/PCB_AHA/data/manifests/task2_seed13_170_50_50.jsonl --image-root /work/home/PCB_AHA/data/Task2-Image-Text-QA_and_CQ_evaluation --out-root /work/home/PCB_AHA/artifacts/analysis/plain_direct_eval100_models
```

## 双轴缩放

```bash
PYTHONPATH=. python experiments/04_ccea_dual_axis/scripts/analysis/run_ccea_dual_axis.py --trace /work/home/PCB_AHA/artifacts/staging/task2_aha_core_v6_eval100_704cc11/trace.jsonl --out-dir /work/home/PCB_AHA/artifacts/analysis/ccea_dual_axis_704cc11/trace_replay
```

## 来源异质性五 seed

三个方法并行：

```bash
for method in direct_repeat prompt_diverse aha_sources; do
  PYTHONPATH=.:experiments/07_source_heterogeneity python experiments/07_source_heterogeneity/scripts/analysis/rerun_exp2_2a_parallel_methods.py run-method --method "$method" --config experiments/07_source_heterogeneity/configs/analysis/task2_exp2_2a_source_heterogeneity.yaml &
done
wait
```

统计：

```bash
PYTHONPATH=.:experiments/07_source_heterogeneity python experiments/07_source_heterogeneity/scripts/analysis/report_exp2_2a_mechanism.py --artifact-dir /work/home/PCB_AHA/artifacts/analysis/exp2_2a_source_heterogeneity_704cc11/fresh_abc_parallel_methods --source-trace /work/home/PCB_AHA/artifacts/staging/task2_aha_core_v6_eval100_704cc11/trace.jsonl --output-dir /work/home/PCB_AHA/artifacts/analysis/exp2_2a_source_heterogeneity_704cc11/fresh_abc_parallel_methods/statistics
```

## 比较方法

MoA / Self-Refine：

```bash
cd experiments/09_comparative_methods/model_sweep
bash run_model_sweep.sh --phase all --models available --methods moa,self_refine --eval-limit 100 --model-workers 2 --resume
```

固定 Candidate Cards 的仲裁对比：

```bash
cd experiments/09_comparative_methods/stage3_compare
bash run_stage3_compare.sh --phase all --runs run1,run2,run3 --arms ccea,chateval,reconcile --model qwen/qwen3-vl-30b-a3b-instruct --resume
```

各模块的详细背景见其 `docs/` 或 README。`manifest.json` 记录模块状态和必须交付的关键文件。
