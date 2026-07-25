# AHA Core v6.0

AHA Core v6.0 is the canonical source-grounded reasoning pipeline.

~~~text
Parallel Experience Admission
→ Parallel Baseline / Raw / Skill Source-Grounded SHG
→ Evidence Fusion
→ Independent Clause Verification
→ Programmatic Logic and Query Polarity
→ Contrastive / Strict Decision
→ all-INVALID Audit Retry
~~~

中文：AHA Core v6.0 只保留新的来源锚定证据流程，不再运行旧 Observation Verification、Inference Edge 或 Alignment Stage3。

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
python scripts/aha/run_experiment.py   --config configs/smoke/task2_aha_core_v6_smoke5.yaml
~~~

Formal Eval100:

~~~bash
python scripts/aha/run_experiment.py   --config configs/formal/task2_aha_core_v6_eval100.yaml
~~~

Resume:

~~~bash
python scripts/aha/run_experiment.py --config <same-config.yaml> --resume
~~~

The runner attempts each failed sample twice. The default sample_error_policy=skip continues the batch, retries failures after the first pass, and reports COMPLETE_WITH_SKIPS if any sample still fails.

## Reproduce the 704cc11 Eval100

The portable reproduction path downloads a checksummed minimal data closure from
the published [aha-core-v6.0.0-repro-704cc11 GitHub Release](https://github.com/Jasper-Liang12138/PCB-AHA/releases/tag/aha-core-v6.0.0-repro-704cc11):

~~~bash
pip install -e '.[task2]'
cp .env.example .env
python -c "import stanza; stanza.download('en', processors='tokenize,pos,lemma,constituency')"
bash scripts/repro/reproduce_704cc11.sh
~~~

The release bundle contains the fixed manifest, the media referenced by the
170 training and 100 evaluation samples, the exact Skill Bank, and the
representation cache. It excludes credentials and prior result artifacts.

See `docs/repro/REPRODUCING_704CC11.md` for data-rights checks, bundle creation,
hash verification, release details, and reproducibility boundaries.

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

## Versions

~~~text
AHA Core: v6.0
CCEA: v5.0-source-grounded-clause-v1
Reproduction tag: aha-core-v6.0.0-repro-704cc11
Method commit: 704cc114bfcb0b642290a0dc97f8dae9b00763f6
~~~
