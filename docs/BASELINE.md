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
