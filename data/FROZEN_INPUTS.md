# Frozen auxiliary release inputs

The original 43-card Skill Bank, ordered 170-training-record Raw-memory index,
and 270-question representation cache have been recovered and verified against
both the historical manifest and the reconstructed public manifest. All 148
unique Skill support IDs belong to the training split; none belong to evaluation.
Raw answer IDs, image paths and representations match the corresponding input
records. These inputs do not include upstream question text or image files.

They are packaged as `eviscale-aaai2027-frozen-inputs.tar.gz`, a release
attachment. The source Git tree contains checksums and verification code;
generated Banks/caches stay outside Git as required by AGENTS.md.
Download the archive from the [paper release](https://github.com/Jasper-Liang12138/EviScale/releases/tag/aaai2027-v1.0.0).

## Obtain and verify

After downloading the frozen-input attachment, run:

```bash
python scripts/data/frozen_inputs.py \
  --archive /path/to/eviscale-aaai2027-frozen-inputs.tar.gz \
  --output-dir /path/to/eviscale-inputs \
  --manifest /path/to/eviscale-data/task2_formal_270.jsonl
```

Use a new output directory. The verifier checks the archive and file digests,
record counts, membership, training support, Raw-memory consistency and, when
provided, reconstructed manifest identity/answers/images before writing files.
It rejects unexpected archive members and links without extracting them.

The core reconstructs Raw experiences from the same ordered training questions
and cached representations. `raw_memory.jsonl` supplies a separately verified
frozen cross-check; it is not required as an extra core YAML setting.

## Provenance

[data/frozen_inputs.json](frozen_inputs.json) records release file hashes and the
original Bank hash before machine-path metadata sanitization. The recovered
files are identical in the author-prepared anonymous code supplement and the
2026-10-31 Qwen8B retry delivery. No Bank was regenerated for this release.

The Bank references historical manifest SHA-256
`78d1e1d3435bdc3a58b771c84b9138bda00b2fd8e686f0afc6bf9041d6efe5dc`.
The public reconstructed manifest has SHA-256
`7f91d00d7ce3833c1a8c845e69e3a03ad2ca477f71038a0d699ad711cb6705d1`.
All 270 records have identical non-metadata fields and order; only metadata
differs. See [manifest_equivalence.json](manifest_equivalence.json) and rerun:

```bash
python scripts/data/compare_manifests.py \
  --original /path/to/original.jsonl \
  --reconstructed /path/to/eviscale-data/task2_formal_270.jsonl
```

The sanitized original-run counts and trace/report hashes are prepared as
`eviscale-aaai2027-run-inventory.json`; its digest is in
[reference_runs.json](reference_runs.json). It covers the original EviScale
runs only, not baseline runs or later failed-item retries. Incomplete requests
are exposed through both requested and historically scored denominators.
These reference results are evaluation artifacts and must never be loaded as
inference inputs.
