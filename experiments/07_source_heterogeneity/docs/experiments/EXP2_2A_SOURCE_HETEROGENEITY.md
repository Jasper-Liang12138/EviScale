# Source Heterogeneity Comparison

This experiment fixes three candidate slots per item and compares where their
complementarity comes from:

1. repeated direct reasoning under different seeds;
2. direct reasoning with different prompts;
3. EviScale Baseline, Raw, and Skill source rollouts.

It measures candidate-level properties only. EA, evidence fusion, clause
verification, and final arbitration are not rerun by this module.

## Configuration

The analysis and formal YAML files in `configs/` define the source traces,
manifest, image root, model settings, seed pool, and external artifact root.
Update those paths for the target environment before running.

## Run

```bash
PYTHONPATH=. python experiments/07_source_heterogeneity/scripts/analysis/exp2_2a_source_heterogeneity.py \
  freeze --config experiments/07_source_heterogeneity/configs/analysis/task2_exp2_2a_source_heterogeneity.yaml

PYTHONPATH=. python experiments/07_source_heterogeneity/scripts/analysis/exp2_2a_source_heterogeneity.py \
  run --config experiments/07_source_heterogeneity/configs/analysis/task2_exp2_2a_source_heterogeneity.yaml

PYTHONPATH=. python experiments/07_source_heterogeneity/scripts/analysis/exp2_2a_source_heterogeneity.py \
  report --config experiments/07_source_heterogeneity/configs/analysis/task2_exp2_2a_source_heterogeneity.yaml
```

The freeze step removes gold labels from candidate-generation inputs. The
reporting step reads gold only after all candidates are generated. Outputs,
frozen candidate files, and seed-specific traces must be written outside the
repository.
