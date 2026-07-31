# EviScale Public Terminology

This document is the public vocabulary source of truth for the EviScale
implementation. It aligns the repository with the paper while preserving
implementation identifiers, YAML keys, trace fields, frozen artifact paths,
and the `704cc11` reproduction contract.

## Framework

| Public term | Definition |
|---|---|
| **EviScale** | The framework and public name of this implementation. |
| **Evidence-Source Test-Time Scaling** | The guiding principle: scale test-time reasoning by exploring distinct evidence sources, then auditing their evidence under a shared decision procedure. |
| **Source-Gated Exploration** | Stage 1. Admit useful external sources and produce source-isolated candidate-evidence records. |
| **Shared Atomic Evidence Construction and Auditing** | Stage 2. Construct a shared atomic evidence pool by strict-equivalence fusion and audit clauses independently. The allowed short form is **Shared Atomic Auditing**. |
| **Candidate-Closed Arbitration** | Stage 3. Apply formal support evaluation, contrastive resolution, and strict forced choice without creating an answer outside the candidate set. |
| **Audit-Constrained Regeneration** | The conditional full-pipeline regeneration loop after decisive all-candidate invalidation. |

## Scaling Axes and Metrics

| Public term | Definition |
|---|---|
| **Candidate-Source Scaling** (`K_C`) | Scaling the number or diversity of isolated candidate sources. |
| **Arbitration-Evidence Scaling** (`K_E`) | Scaling the evidence available to candidate-closed clause auditing. |
| **Candidate Ceiling (Oracle Upper Bound)** | The accuracy attainable when selecting the correct answer from the generated candidate set. |
| **Final Accuracy** | The deployable accuracy of EviScale's final decision. |

## Compatibility Mapping

The following names remain valid only as legacy internal identifiers or
compatibility references. New public prose should use the public terms above.

| Legacy internal identifier | Public term |
|---|---|
| AHA Core | EviScale implementation |
| EA / Experience Admission | Source Admission |
| SHG | Source-Isolated Rollouts |
| CCEA | Internal implementation label spanning Stage 2 and Stage 3 |
| Candidate Oracle | Candidate Ceiling (Oracle Upper Bound) |
| Strict Accuracy | Final Accuracy |
| Audit Retry | Audit-Constrained Regeneration |

Implementation identifiers, Python APIs, YAML keys, trace fields, frozen
artifact paths, and historical result schemas intentionally remain unchanged.
They are necessary to reproduce and analyze the pinned `704cc11` release.
