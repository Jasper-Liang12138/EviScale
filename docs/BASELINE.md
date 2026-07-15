# AHA v4.2 Reference Baseline

The pre-refactor 100-sample reference is registered from:

```text
/work/home/PCB_AHA/archive/legacy_full_20260715/runs/ccef_v42_replay100_run1/report.json
```

Historical values:

| Metric | Value |
|---|---:|
| Evidence adjudication accuracy | 0.75 |
| Candidate oracle accuracy | 0.78 |
| Oracle gap | 0.03 |
| Unresolved rate | 0.05 |
| E rate | 0.01 |

This is a `legacy_reference`, not a formal AHA run, because the original workspace had no Git commit provenance. The first formal AHA baseline must be regenerated from the `aha-core-v4.2.0` tag and promoted through `validate_run.py`.

---

# AHA v4.2 参考基线（中文）

重构前的 100 样本参考结果登记自：

```text
/work/home/PCB_AHA/archive/legacy_full_20260715/runs/ccef_v42_replay100_run1/report.json
```

历史指标：

| 指标 | 数值 |
|---|---:|
| 证据裁决准确率 | 0.75 |
| 候选 Oracle 准确率 | 0.78 |
| Oracle 差距 | 0.03 |
| 未决率 | 0.05 |
| E 选项比例 | 0.01 |

该结果属于 `legacy_reference`，不是正式 AHA 实验，因为原工作目录没有可追溯的 Git commit。首个正式 AHA 基线必须从 `aha-core-v4.2.0` 标签重新运行，并通过 `validate_run.py` 校验后晋升为正式结果。
