# Experiment Path Compatibility

The public experiment root is `experiments/`. The former `experiment/` path is a legacy symlink for historical commands; all new documentation and commands must use `experiments/`.

## `02_model_matrix`

- Configuration is read from `02_model_matrix/configs/formal/`.
- The private `model_matrix.py` is in `02_model_matrix/scripts/aha/`.
- The EviScale runner is invoked from the repository root at `scripts/aha/run_experiment.py`.
- `AHA_CORE_ROOT` may override the core root for compatibility.
- The original runner is retained in `02_model_matrix/source_snapshots/`.

## `06_all_evidence_oneshot`

- EviScale common modules are loaded from the repository root.
- Experiment-specific modules are loaded from `06_all_evidence_oneshot/eviscale/experiments/`.
- The original runner is retained in `06_all_evidence_oneshot/source_snapshots/`.

## `07_source_heterogeneity`

- The experiment retains its internal `scripts.analysis` imports.
- Tests use local `conftest.py` to add both the core root and experiment root.
- The current formal configuration is copied into this module's `configs/formal/` for five-seed runners.

## `09_comparative_methods`

- `model_sweep` and `stage3_compare` run from the published delivery paths.
- The Stage 3 comparison uses `09_comparative_methods/common/jinbin_common_client.py`.
- The legacy `ccea` arm invokes the current EviScale implementation through `--aha-root`.
- Third-party repositories, frozen inputs, and results are not copied.

Other modules retain their original layout or load shared dependencies from the repository root.
