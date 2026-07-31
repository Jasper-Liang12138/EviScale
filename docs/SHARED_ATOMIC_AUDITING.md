# Shared Atomic Evidence Construction and Auditing

**Shared Atomic Evidence Construction and Auditing** is Stage 2 of EviScale.
It constructs a candidate-agnostic shared evidence space, then independently
audits the atomic clauses needed by candidate-closed arbitration.

```text
Answer-supporting evidence from source-isolated rollouts
-> anonymous strict-equivalence fusion
-> shared atomic evidence pool
-> one independent verifier call per clause
-> ENTAILED / CONTRADICTED / NEI
```

## Strict-Equivalence Fusion

Fusion merges only evidence records that express the same complete,
source-grounded proposition. It never generates evidence text, votes by
source, or introduces a new fact. The resulting shared atomic evidence pool
therefore remains traceable to the evidence emitted by the isolated rollouts.

## Independent Clause Auditing

Each verifier call receives one anonymous clause, the shared atomic evidence
pool, and the current image. It may use several evidence records. A non-NEI
verdict must cite valid decisive evidence identifiers. Missing evidence is not
contradiction. The verifier does not see source identity, candidate answer
labels, query polarity, or the logical structure connecting clauses.

Stage 3 consumes these verdicts to perform Candidate-Closed Arbitration:
programmatic support evaluation, contrastive resolution, and strict forced
choice. When every candidate is decisively invalid and an untried answer
exists, EviScale may run Audit-Constrained Regeneration; NEI alone never
excludes an answer.

## Legacy Compatibility

`CCEA` is a legacy internal identifier spanning the implementation of this
stage and Candidate-Closed Arbitration. It remains in APIs, configurations,
traces, and historical artifacts for compatibility; it is not a public pipeline
stage. See [Public Terminology](TERMINOLOGY.md) for the canonical vocabulary.
