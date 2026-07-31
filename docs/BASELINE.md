# EviScale v6.0 Reference

Pinned `704cc11` reproduction reference, Task2 Eval100:

```text
Final Accuracy:                         76/100
Candidate Ceiling (Oracle Upper Bound): 80/100
Baseline:                               73/100 overall (73/96 active)
Raw:                                    70/100 overall (70/95 active)
Skill:                                  70/100 overall (70/91 active)
```

Configuration: `qwen/qwen3-vl-30b-a3b-instruct`, Simple Kimi Bank, all Source-Isolated Rollout temperatures at 0.8, Independent Clause Auditing, and at most two Audit-Constrained Regeneration rounds.

These values come from `/work/home/PCB_AHA/artifacts/staging/task2_aha_core_v6_eval100_704cc11/report.json`. The earlier 75/78 table was a migration-acceptance threshold/result and is not the pinned `704cc11` reproduction result. Source accuracies above use the full 100-sample denominator; active-only counts are shown separately to make abstentions visible.

Formal v6 acceptance criteria:

- 100 canonical results and zero final skipped samples.
- Final Accuracy at least 75%.
- Candidate Ceiling (Oracle Upper Bound) at least 78%.
- Complete source, audit, token, cost, and retry metrics.
- Historical v4.2 artifacts remain read-only.

The archived v4.2 implementation is characterization data, not an executable compatibility mode in EviScale v6.
