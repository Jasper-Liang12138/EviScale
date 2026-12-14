# EviScale

**Evidence-Source Test-Time Scaling for Multimodal Printed Circuit Board Reasoning**

AAAI 2027 paper companion repository. See the [additional appendix](paper/additional-appendix.pdf),
[reproduction guide](docs/REPRODUCING.md), [artifact availability](docs/ARTIFACT_AVAILABILITY.md),
and [release checklist](docs/RELEASE.md).

This repository supplies runnable implementations and analysis tools. The original 43-card Skill Bank, 170-row Raw-memory index and 270-row
representation cache are packaged as checksummed release attachments; see
[data/FROZEN_INPUTS.md](data/FROZEN_INPUTS.md). Original source traces and
complete request records are not included in the source checkout.
The unit of evaluation is an image–text question: sharing an image does not
make two questions identical. See the protocol in the additional appendix.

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
mkdir -p configs/local
cp configs/examples/task2_smoke5.yaml configs/local/smoke5.yaml
# Edit paths and configure OPENROUTER_API_KEY; see docs/REPRODUCING.md.
python scripts/aha/run_experiment.py --config configs/local/smoke5.yaml
~~~

Formal Eval100:

~~~bash
cp configs/examples/task2_eval100.yaml configs/local/eval100.yaml
# Edit paths and set a unique run_id before execution.
python scripts/aha/run_experiment.py --config configs/local/eval100.yaml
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
for the frozen claim-to-material map.

## Provenance

[`experiments/manifest.json`](experiments/manifest.json) is the authoritative
mapping from each paper claim to its runnable material. Each entry declares its
formal or ablation status, code directory, guide, configuration, executable
script, required external input manifest or source trace, model role, expected
outputs, and reported metric names.

Use the repository commit associated with the paper release. Preserve that
commit identifier with the resolved configuration, input checksums, model
identifier, and output directory in the external run artifact. Do not replace
a paper artifact in place.

## External Inputs

### Data Preparation

The paper's Eval100 input is reconstructed from the official PCB-Bench checkout
using the pinned source commit and deterministic preparation script. See
[`data/README.md`](data/README.md). The repository stores the 270-row formal
selection and checksums, but does not redistribute PCB-Bench questions or images.

The following inputs are supplied by the reproducer and are never committed:

| Input class | Used by |
|---|---|
| Task manifest and image root | Formal Eval100 and verifier-based ablations |
| Source trace with locked hypotheses and evidence | Trace replay and evidence-sharing analyses |
| Frozen auxiliary release asset | Skill Bank, Raw-memory index and representation cache |
| Model credential file | Any run that calls a VLM |

Use the selected YAML configuration or command-line arguments to provide these
paths. Do not commit environment-specific paths or credentials.

## Generated Outputs

Write outputs to a new directory outside the repository. Depending on the
entry, this can include resolved configuration, status, trace, attempts,
failures, reports, generated tables, figures, verifier-call caches, and
bootstrap arrays. These outputs are ignored by Git by design.

## Delivery Scope

The public supplement includes eight paper experiment modules:

- `01_main_method_comparison`
- `02_evidence_duplication_fusion`
- `03_source_admission_gate`
- `04_ccea_dual_axis`
- `05_evidence_sharing`
- `06_mixed_all_evidence_comparison`
- `07_source_heterogeneity`
- `08_eviscale_core`

Other experimental history, datasets, result records, and generated artifacts
are excluded. [`docs/EXPERIMENT_GUIDE.md`](docs/EXPERIMENT_GUIDE.md) describes
the core runtime and end-to-end evaluation procedure.

## Citation

Use [CITATION.cff](CITATION.cff) for repository citation metadata. Proceedings
pages and DOI will be added when assigned; none are invented here.

## License and third-party materials

The code license is MIT; see [LICENSE](LICENSE). It covers original
repository code only. Dataset, model, paper, and third-party terms are described
in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
