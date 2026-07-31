# EviScale

**EviScale** implements **Evidence-Source Test-Time Scaling**: it explores isolated evidence sources, audits shared atomic evidence, and makes a candidate-closed final decision.

```text
Source-Gated Exploration
-> Shared Atomic Evidence Construction and Auditing
-> Candidate-Closed Arbitration
-> Audit-Constrained Regeneration only after decisive all-candidate invalidation
```

中文：EviScale 是一个基于证据来源的测试时扩展框架。它保留来源隔离、共享原子证据审计和候选闭合仲裁；不再使用旧的 Observation Verification、Inference Edge 或 Alignment 流程。

See [Public Terminology](docs/TERMINOLOGY.md) for the canonical vocabulary and [Shared Atomic Auditing](docs/SHARED_ATOMIC_AUDITING.md) for Stage 2.

## Invariants

- Source Admission admits experience and never answers the problem.
- Source-Isolated Rollouts keep Baseline, Raw, and Skill separate; each locks at most one answer.
- Every grounded evidence record supports its source answer and references an allowed asset.
- Strict-Equivalence Fusion merges only strict equivalents and never generates evidence text.
- Independent Clause Auditing receives anonymous clauses and evidence; it never sees source identity, query polarity, or AND/OR structure.
- Programmatic Support Evaluation validates contracts and executes formal logic; it does not reinterpret clause truth.
- Candidate-Closed Arbitration cannot create an answer outside non-empty source rollouts.
- Task-specific answer alphabets, polarity rules, special options, and PCB fields remain in adapters.

## Installation

Core:

```bash
pip install -e .
```

Task2 support:

```bash
pip install -e '.[task2]'
```

Equivalent requirements file:

```bash
pip install -r requirements-task2.txt
```

## Run

Smoke5:

```bash
python scripts/aha/run_experiment.py --config configs/smoke/task2_aha_core_v6_smoke5.yaml
```

Formal Eval100:

```bash
python scripts/aha/run_experiment.py --config configs/formal/task2_aha_core_v6_eval100.yaml
```

Resume:

```bash
python scripts/aha/run_experiment.py --config <same-config.yaml> --resume
```

The runner attempts each failed sample twice. The default `sample_error_policy=skip` continues the batch, retries failures after the first pass, and reports `COMPLETE_WITH_SKIPS` if any sample still fails.

## Reproduce the 704cc11 Eval100

The portable reproduction path downloads a checksummed minimal data closure from the published [aha-core-v6.0.0-repro-704cc11 GitHub Release](https://github.com/Jasper-Liang12138/PCB-AHA/releases/tag/aha-core-v6.0.0-repro-704cc11):

```bash
pip install -e '.[task2]'
cp .env.example .env
python -c "import stanza; stanza.download('en', processors='tokenize,pos,lemma,constituency')"
bash scripts/repro/reproduce_704cc11.sh
```

The release bundle contains the fixed manifest, the media referenced by the 170 training and 100 evaluation samples, the exact Skill Bank, and the representation cache. It excludes credentials and prior result artifacts.

See [Reproducing EviScale 704cc11](docs/repro/REPRODUCING_704CC11.md) for data-rights checks, bundle creation, hash verification, release details, and reproducibility boundaries.

## Artifacts

```text
config.resolved.yaml
provenance.json
status.json
trace.jsonl
attempts.jsonl
failures.jsonl
run_segments.jsonl
report.json
```

Legacy v4.2 traces remain readable. Legacy configurations are rejected rather than silently converted.

## Implementation Compatibility

```text
EviScale implementation: v6.0
Internal adjudication identifier: v5.0-source-grounded-clause-v1
Reproduction tag: aha-core-v6.0.0-repro-704cc11
Method commit: 704cc114bfcb0b642290a0dc97f8dae9b00763f6
```

The internal `aha_version` and `ccea_version` configuration keys remain unchanged for frozen-run compatibility.
