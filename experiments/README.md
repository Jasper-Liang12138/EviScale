# EviScale Paper Experiment Package

This directory is the frozen, public index for paper experiments. The
machine-readable claim-to-material mapping is
[`manifest.json`](manifest.json). The provenance, input, output, and delivery
rules are defined in this document.

Only code, configurations, tests, and reproduction guides are versioned here.
Datasets, traces, model responses, figures, caches, credentials, and generated
reports remain external to the repository.

## Claim Map

| Artifact ID | Experiment type | Paper claim | Materials |
|---|---|---|---|
| `eviscale_eval100` | Formal | End-to-end EviScale evaluation | Core runner + `08_eviscale_core` guide |
| `ccea_dual_axis` | Ablation | Candidate and evidence source scaling | `04_ccea_dual_axis` |
| `evidence_sharing` | Ablation | Value of shared atomic evidence | `05_evidence_sharing` |
| `source_heterogeneity` | Ablation | Complementarity of isolated sources | `07_source_heterogeneity` |
| `eviscale_core_mechanisms` | Ablation | Core mechanism analyses | `08_eviscale_core` |

The manifest records the code directory, guide, configuration, executable
script, required external inputs, output contract, and reported metric names
for every row above. It records no trace, metric value, cache, or credential.

## Reproduction

Run commands from the repository root with `PYTHONPATH=.`. Each experiment guide
describes the external inputs. Use a new output directory outside this
repository for every run.

```bash
python experiments/04_ccea_dual_axis/scripts/analysis/run_ccea_dual_axis.py --help
python experiments/05_evidence_sharing/scripts/analysis/run_ccea_evidence_sharing.py --help
python experiments/07_source_heterogeneity/scripts/analysis/exp2_2a_source_heterogeneity.py --help
python experiments/08_eviscale_core/scripts/analysis/run_eviscale_offline.py --help
```

Before reporting a paper result, verify that the selected manifest entry,
configuration, external input set, and generated output directory match. The
core implementation is always imported from `eviscale/`; experiment modules
only provide paper-specific analysis runners, configuration, tests, and
instructions.

## Provenance

[`manifest.json`](manifest.json) is the authoritative mapping from each paper
claim to its runnable material. Each entry declares its formal or ablation
status, code directory, guide, configuration, executable script, required
external input manifest or source trace, model role, expected outputs, and
reported metric names.

Use the repository commit associated with the paper release. Preserve that
commit identifier with the resolved configuration, input checksums, model
identifier, and output directory in the external run artifact. Do not replace
a paper artifact in place.

## External Inputs

The following inputs are supplied by the reproducer and are never committed:

| Input class | Used by |
|---|---|
| Task manifest and image root | Formal Eval100 and verifier-based ablations |
| Source trace with locked hypotheses and evidence | Trace replay and evidence-sharing analyses |
| Skill Bank and signature cache | Source Admission and Skill rollout |
| Model credential file | Any run that calls a VLM |

Use the selected YAML configuration or command-line arguments to provide these
paths. Do not commit environment-specific paths or credentials.

## Generated Outputs

Write outputs to a new directory outside the repository. Depending on the
entry, this can include resolved configuration, status, trace, attempts,
failures, reports, generated tables, figures, verifier-call caches, and
bootstrap arrays. These outputs are ignored by Git by design.

## Delivery Scope

The public supplement includes exactly four experiment modules:

- `04_ccea_dual_axis`
- `05_evidence_sharing`
- `07_source_heterogeneity`
- `08_eviscale_core`

Other experimental history, datasets, result records, and generated artifacts
are excluded. The root [`README.md`](../README.md) and
[`docs/EXPERIMENT_GUIDE.md`](../docs/EXPERIMENT_GUIDE.md) describe the core
runtime and end-to-end evaluation procedure.
