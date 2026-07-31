# EviScale Paper Experiments

This directory contains only the code, configurations, tests, and guides needed
to reproduce the paper experiments. Datasets, traces, model responses, figures,
caches, credentials, and generated reports must remain outside the repository.

| Directory | Paper experiment | Primary entry point |
|---|---|---|
| `04_ccea_dual_axis` | Candidate-source and evidence-source scaling | `scripts/analysis/run_ccea_dual_axis.py` |
| `05_evidence_sharing` | Evidence-sharing ablation | `scripts/analysis/run_ccea_evidence_sharing.py` |
| `07_source_heterogeneity` | Source heterogeneity comparison | `scripts/analysis/exp2_2a_source_heterogeneity.py` |
| `08_eviscale_core` | Core mechanism analyses | `scripts/analysis/run_eviscale_offline.py` |

Run commands from the repository root with `PYTHONPATH=.`. Each experiment guide
describes its required external inputs and writes outputs to a user-selected
directory outside this repository.

```bash
python experiments/04_ccea_dual_axis/scripts/analysis/run_ccea_dual_axis.py --help
python experiments/05_evidence_sharing/scripts/analysis/run_ccea_evidence_sharing.py --help
python experiments/07_source_heterogeneity/scripts/analysis/exp2_2a_source_heterogeneity.py --help
python experiments/08_eviscale_core/scripts/analysis/run_eviscale_offline.py --help
```
