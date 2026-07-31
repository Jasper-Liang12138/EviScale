# Legacy Source Map and Terminology Compatibility

This page records historical source locations and the public terminology used
by EviScale. It is a compatibility reference, not the preferred vocabulary for
new public documentation.

## Public Terminology Mapping

| Legacy internal identifier | Public term |
|---|---|
| AHA Core | EviScale implementation |
| EA / Experience Admission | Source Admission |
| SHG | Source-Isolated Rollouts |
| CCEA | Internal implementation label spanning Stage 2 and Stage 3 |
| Candidate Oracle | Candidate Ceiling (Oracle Upper Bound) |
| Strict Accuracy | Final Accuracy |
| Audit Retry | Audit-Constrained Regeneration |

Implementation identifiers, YAML keys, trace fields, and frozen artifact paths
are intentionally unchanged to preserve `704cc11` reproducibility. See
[Public Terminology](TERMINOLOGY.md) for definitions.

## Frozen Pre-Refactor Workspace

The complete pre-refactor workspace is frozen at:

```text
/work/home/PCB_AHA/archive/legacy_full_20260715/
```

Relevant historical implementations:

| Purpose | Legacy path |
|---|---|
| CCEF/CCEA v4.2 core | `pcb_skillgrpo/task2_ccef/` |
| Task2 Skill v4.2 | `pcb_skillgrpo/task2_ccef/skill_bank_v42.py` |
| Task2 Skill v4.4 | `pcb_skillgrpo/task2_ccef/skill_bank_v44.py` |
| Task2 Skill v4.5 | `pcb_skillgrpo/task2_ccef/skill_bank_v45.py` |
| Task2 Skill v4.6 | `pcb_skillgrpo/task2_ccef/skill_bank_v46.py` |
| v4.4 builder CLI | `scripts/build_task2_skill_bank_v44.py` |
| v4.5 builder CLI | `scripts/build_task2_skill_bank_v45.py` |
| v4.6 builder CLI | `scripts/build_task2_skill_bank_v46.py` |

Recover v4.4 or v4.5 by extracting only its Builder implementation into a new
`skill_builders/task2/` plugin. Never overwrite the EviScale implementation
with the legacy package.
