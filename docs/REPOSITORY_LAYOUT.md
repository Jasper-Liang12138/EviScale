# Repository layout

```text
eviscale/              generic runtime and task adapters
  adapters/            task-specific semantics and admission
  stages/              source admission, isolated rollouts and arbitration
skill_builders/        task-specific Skill Bank construction
scripts/runtime/           runtime command-line entry points
scripts/data/          deterministic upstream data preparation
scripts/release/       offline publication checks
configs/examples/      portable, explicitly editable templates
configs/local/         ignored user configurations
configs/formal/        historical formal settings (lab paths retained)
configs/smoke/         historical smoke settings
experiments/           eight paper controls and claim-to-material manifest
data/                  selection IDs, provenance and checksums; no source images
paper/                 author-supplied additional appendix and provenance
tests/                 unit, architecture and characterization checks
docs/                  architecture, reproduction, availability and release guide
.github/workflows/     offline CI; no API credentials required
```

Keep outputs, datasets, generated Banks, traces and caches outside the checkout.
Internal EviScale/CCEA identifiers are retained for trace and API compatibility.
Historical planning notes under docs/superpowers are development records;
current public setup instructions are in docs/REPRODUCING.md.
