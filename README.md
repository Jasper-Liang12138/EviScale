# EviScale

EviScale is a source-grounded reasoning pipeline for evidence-aware visual question answering.

~~~text
Parallel Experience Admission
→ Parallel Baseline / Raw / Skill Source-Grounded SHG
→ Evidence Fusion
→ Independent Clause Verification
→ Programmatic Logic and Query Polarity
→ Contrastive / Strict Decision
→ all-INVALID Audit Retry
~~~

中文：EviScale 使用来源锚定证据流程，不运行旧 Observation Verification、Inference Edge 或 Alignment Stage3。

## Invariants

- EA admits experience and never answers.
- Baseline, Raw, and Skill remain isolated and each locks at most one answer.
- Every SHG evidence item supports its source answer and references an allowed asset.
- Evidence Fusion merges only strict equivalents and never generates evidence text.
- Clause Verifier receives anonymous clauses/evidence and never sees source identity, query polarity, or AND/OR structure.
- Python validates contracts and executes logic; it does not reinterpret Clause truth.
- CCEA cannot create an answer outside non-empty SHG hypotheses.
- Task-specific answer alphabets, polarity rules, special options, and PCB fields stay in adapters.

## Installation

Core:

~~~bash
pip install -e .
~~~

Task2 support:

~~~bash
pip install -e '.[task2]'
~~~

Equivalent requirements file:

~~~bash
pip install -r requirements-task2.txt
~~~

## Run

Smoke5:

~~~bash
python scripts/aha/run_experiment.py   --config configs/smoke/task2_smoke5.yaml
~~~

Formal Eval100:

~~~bash
python scripts/aha/run_experiment.py   --config configs/formal/task2_eval100.yaml
~~~

Resume:

~~~bash
python scripts/aha/run_experiment.py --config <same-config.yaml> --resume
~~~

The runner attempts each failed sample twice. The default sample_error_policy=skip continues the batch, retries failures after the first pass, and reports COMPLETE_WITH_SKIPS if any sample still fails.

## Artifacts

~~~text
config.resolved.yaml
provenance.json
status.json
trace.jsonl
attempts.jsonl
failures.jsonl
run_segments.jsonl
report.json
~~~

Legacy v4.2 traces remain readable. Legacy configs are rejected rather than silently converted.

## Delivery

The runnable source in this repository is the formal EviScale delivery. The
`experiments/` directory is the paper reproducibility package and is not
imported by the core package. See [`experiments/README.md`](experiments/README.md)
for the frozen claim-to-material map and
[`experiments/PROVENANCE.md`](experiments/PROVENANCE.md) for input and output
provenance rules.
