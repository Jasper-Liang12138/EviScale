# Experiment Provenance and Scope

## Reference Versions

- Public delivery root: `/work/home/PCB_AHA/AHA_core_method/experiments`
- Documentation migration base: `5bf028eeed56fe438a80acef64923d9e0e72c177`
- Frozen 76% EviScale reference commit: `704cc114bfcb0b642290a0dc97f8dae9b00763f6`

## Source Inventory

| Delivery directory | Original source | Base version | Public status |
|---|---|---|---|
| `00_core_reproduction` | Frozen EviScale reproduction tools | `5bf028e` | Reference |
| `01_source_grounded_ccea_history` | `ccea_stanza_audit` | `37a8813` + session snapshot | Historical only |
| `02_model_matrix` | v6 integration workspace | `5d8b5ec` | Paper-facing |
| `03_direct_baselines` | direct and multi-hypothesis workspace | session snapshot | Baseline / historical |
| `04_ccea_dual_axis` | dual-axis workspace | `704cc11` | Paper-facing |
| `05_evidence_sharing` | evidence-sharing workspace | `704cc11` | Paper-facing |
| `06_all_evidence_oneshot` | one-shot workspace | `704cc11` | Paper-facing |
| `07_source_heterogeneity` | source-heterogeneity workspace | `704cc11` | Paper-facing |
| `08_eviscale_core` | EviScale core experiment workspace | `704cc11` | Paper-facing |
| `09_comparative_methods/model_sweep` | comparative-method workspace | session snapshot | Paper-facing comparison |
| `09_comparative_methods/stage3_compare` | Stage 3 comparison workspace | session snapshot | Paper-facing comparison |
| `99_archive` | replaced diagnostic workspaces | historical snapshots | Historical only |

Machine-readable provenance is in `SOURCE_WORKTREES.tsv`; `manifest.json` lists key delivery files. Historical directories are retained for traceability and are not EviScale v6 reference results.

## Boundaries

Migration changes only delivery roots, local module imports, and public instructions. It does not change prompts, sampling, token budgets, candidate or evidence generation, clause verdicts, bundles, final decisions, or metric formulas. Artifacts, traces, credentials, caches, and generated Banks are excluded.
