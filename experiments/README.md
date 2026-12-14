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
| `main_method_comparison` | Formal | Main-table comparison: four models × eight methods × five seeds | `01_main_method_comparison` |
| `evidence_duplication_fusion` | Ablation | Equivalence fusion suppresses duplicate-driven arbitration uncertainty | `02_evidence_duplication_fusion` |
| `source_admission_gate` | Ablation | Raw and Skill admission gates filter inapplicable external evidence | `03_source_admission_gate` |
| `ccea_dual_axis` | Ablation | Candidate and evidence source scaling | `04_ccea_dual_axis` |
| `evidence_sharing` | Ablation | Value of shared atomic evidence | `05_evidence_sharing` |
| `mixed_all_evidence_comparison` | Baseline | Mixed/All-Evidence comparison: four models × five seeds | `06_mixed_all_evidence_comparison` |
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
python experiments/01_main_method_comparison/scripts/plan_experiments.py --root experiments/01_main_method_comparison
python experiments/02_evidence_duplication_fusion/scripts/run_evidence_duplication_fusion.py --help
python experiments/03_source_admission_gate/scripts/run_source_admission_gate.py --help
python experiments/04_ccea_dual_axis/scripts/analysis/run_ccea_dual_axis.py --help
python experiments/05_evidence_sharing/scripts/analysis/run_ccea_evidence_sharing.py --help
python experiments/06_mixed_all_evidence_comparison/scripts/validate_matrix.py
python experiments/06_mixed_all_evidence_comparison/scripts/run_matrix.py --help
python experiments/06_mixed_all_evidence_comparison/scripts/runtime/run_mixed_all_evidence.py --help
python experiments/07_source_heterogeneity/scripts/analysis/exp2_2a_source_heterogeneity.py --help
python experiments/08_eviscale_core/scripts/analysis/run_eviscale_offline.py --help
```

Before reporting a paper result, verify that the selected manifest entry,
configuration, external input set, and generated output directory match. The
core implementation is always imported from `eviscale/`; experiment modules
only provide paper-specific analysis runners, configuration, tests, and
instructions.
