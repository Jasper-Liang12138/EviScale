# Paper Experiment Provenance

## Frozen Claim Map

[`manifest.json`](manifest.json) is the authoritative mapping from each
paper claim to its runnable material. Every entry declares:

- the formal or ablation status;
- the code directory, reproduction guide, configuration, and executable script;
- the required external input manifest or source trace;
- the configured model role;
- expected generated outputs and the metric names used for reporting.

The manifest is intentionally descriptive, not a result store. It contains no
measured accuracy, source trace, model response, figure, cache, credential, or
absolute machine-specific path.

## Versioning

Run each experiment from the repository commit associated with the paper
release. Preserve that commit identifier together with the resolved
configuration, input checksums, model identifier, and output directory in the
external run artifact. Do not replace a paper artifact in place.

The reusable implementation lives in `eviscale/`. The four experiment modules
under this directory provide only paper-specific analysis and reproduction
material; they do not replace or fork the core pipeline.

## External Inputs

The following inputs are supplied by the reproducer and are never committed:

| Input class | Used by |
|---|---|
| Task manifest and image root | Formal Eval100 and verifier-based ablations |
| Source trace with locked hypotheses and evidence | Trace replay and evidence-sharing analyses |
| Skill Bank and signature cache | Source Admission and Skill rollout |
| Model credential file | Any run that calls a VLM |

Use the paths declared by the selected YAML configuration or command-line
arguments. Adapt environment-specific paths before running; do not commit those
adaptations when they contain local locations or credentials.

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
runtime and the end-to-end evaluation procedure.
