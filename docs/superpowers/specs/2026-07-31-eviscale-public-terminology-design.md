# EviScale Public Terminology Migration

## Goal

Make the public repository, experiment entry points, and reproducibility
documentation use the same terminology as the AAAI manuscript. The migration
changes presentation only. It does not alter the EviScale algorithm, model
prompts, experiment configurations, Python API, artifact schema, or the
read-only `704cc11` reproduction path.

## Canonical Vocabulary

| Level | Canonical public term | Meaning |
| --- | --- | --- |
| Framework | EviScale | The complete Evidence-Source Test-Time Scaling framework. |
| Principle | Evidence-Source Test-Time Scaling | Varying admissible evidence conditions around a fixed model. |
| Axis | Candidate-Source Scaling | Scaling the source-conditioned candidate space, denoted `K_C`. |
| Axis | Arbitration-Evidence Scaling | Scaling the shared evidence available to arbitration, denoted `K_E`. |
| Stage 1 | Source-Gated Exploration | Source Admission followed by Source-Isolated Rollouts. |
| Stage 2 | Shared Atomic Evidence Construction and Auditing | Strict-Equivalence Fusion, Shared Atomic Evidence Pool construction, and Independent Clause Auditing. |
| Stage 3 | Candidate-Closed Arbitration | Programmatic Support Evaluation, Contrastive Resolution, and Strict Forced Choice. |
| Conditional loop | Audit-Constrained Regeneration | A new full round only after all proposed candidates are decisively invalidated. |
| Candidate upper bound | Candidate Ceiling (Oracle Upper Bound) | Analysis-only accuracy available from the generated candidate set. |
| Deployable outcome | Final Accuracy | Accuracy of Candidate-Closed Arbitration. |

The short form `Shared Atomic Auditing` is allowed only after the full Stage 2
name has appeared in the same document.

## Legacy Mapping

Legacy implementation identifiers remain valid only in an explicitly marked
internal or historical context.

| Internal or historical identifier | Public wording |
| --- | --- |
| AHA Core | EviScale implementation |
| EA / Experience Admission | Source Admission |
| SHG | Source-Isolated Rollouts |
| CCEA | Shared Atomic Evidence Construction and Auditing plus Candidate-Closed Arbitration, depending on the operation described |
| Atomic Observation / AO | Atomic Evidence / AE |
| Candidate Oracle | Candidate Ceiling (Oracle Upper Bound) |
| Strict Accuracy | Final Accuracy |
| Audit Retry | Audit-Constrained Regeneration |

`CCEA` must not be presented as a public pipeline stage because it spans parts
of both Stage 2 and Stage 3. It may appear in a compatibility table, old trace
reader, or historical artifact name.

## Scope

### Included

- `README.md`, public architecture and reproducibility documents, experiment
  READMEs, and public script help text.
- A new `docs/TERMINOLOGY.md` as the sole source of truth.
- Renaming the public experiment landing directory from `experiment/` to
  `experiments/` after its curated contents are committed.
- A paper-to-repository vocabulary map and a migration note for the frozen
  `704cc11` artifacts.

### Excluded

- Python module, class, function, configuration key, trace field, result JSON,
  and artifact directory renames.
- Prompt, schema, retrieval, fusion, verification, arbitration, sampling,
  budget, and metric changes.
- Rewriting historical experiments or regenerated result artifacts.
- Altering the existing portable reproduction bundle or its checksums.

## Public Documentation Structure

The repository will expose this hierarchy:

```text
EviScale
  Evidence-Source Test-Time Scaling
  ├── Source-Gated Exploration
  ├── Shared Atomic Evidence Construction and Auditing
  └── Candidate-Closed Arbitration

experiments/
  ├── 00_core_reproduction/
  ├── 03_direct_baselines/
  ├── 04_candidate_arbitration/
  ├── 05_shared_evidence/
  ├── 07_source_heterogeneity/
  ├── 08_evidence_scaling/
  ├── 09_comparative_methods/
  └── archive/
```

Only experiments that are cited by the paper or reproduce a reported result
remain visible at the top level. Historical prototypes stay in `archive/` and
must be labelled as non-reference material.

## Compatibility Rules

- Existing YAML and result fields retain their keys. Public documentation may
  show a canonical label followed once by the internal key in parentheses.
- Existing `704cc11` trace analysis remains readable without conversion.
- Existing command paths keep a temporary compatibility wrapper after the
  `experiment/` to `experiments/` move. New documentation uses only
  `experiments/`.
- The reproduction bundle continues to reproduce the pinned method commit;
  terminology-only commits do not change its algorithmic provenance.

## Acceptance Criteria

- The README identifies the framework as EviScale and presents the three
  canonical stages in order.
- Public documents use no unqualified `AHA`, `EA`, `SHG`, or `CCEA` as a
  framework or stage name.
- `docs/TERMINOLOGY.md` covers every public-to-internal mapping above.
- Every paper-facing experiment README states its EviScale stage or scaling
  axis using canonical terminology.
- Commands, links, the reproduction guide, and the `704cc11` checksum path
  remain valid.
- No source code, YAML keys, trace schema, prompt, or recorded result changes.
