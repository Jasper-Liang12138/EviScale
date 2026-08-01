# PCB-Bench Eval100 Data Preparation Design

## Objective

Provide a lightweight, deterministic way to reconstruct the exact PCB-Bench
Eval100 input used by EviScale without redistributing PCB-Bench questions or
images. The public repository will contain source provenance, the locked source
record identifiers, checksums, preparation code, tests, and usage instructions.

## Upstream Source

The only accepted upstream is the official PCB-Bench repository:

```text
https://github.com/digailab/PCB-Bench.git
```

The preparation contract is pinned to commit:

```text
7a4e48505c3f80b107dd798ee9ff71898886f4a9
```

EviScale uses the multiple-choice records from these two official files:

```text
Task2-Image-Text-QA_and_CQ_evaluation/data/processed/
  Image-Text-Common-Basic-Component-Recognition_334_multiple_choice_en.jsonl
  Image-Text_CQ_Routing_Easy_Trace-Type-Identification_11.jsonl
```

The official repository states that PCB-Bench is openly licensed but currently
does not include a standalone LICENSE file. EviScale therefore will not copy,
repackage, or relicense upstream questions or images.

## Public Repository Layout

```text
data/
  README.md
  pcb_bench_source.json
  formal_selection.tsv
  checksums.json
scripts/data/
  prepare_pcb_bench.py
tests/data/
  test_prepare_pcb_bench.py
```

`pcb_bench_source.json` records the official repository, pinned commit, source
file paths, and citation metadata. `formal_selection.tsv` contains exactly 270
rows with the canonical EviScale sample ID, `train`, `val`, or `test` split, and a
namespaced upstream identifier in frozen output order. Each source identifier
combines the source file key and the upstream `Id`, so numeric IDs reused across
files remain unambiguous. `checksums.json` records the expected source-file
hashes, selection-file digest, output sample-ID digest, and normalized manifest
digest.

No upstream JSONL record, image, model output, credential, cache, or generated
manifest is committed.

## Preparation Interface

The public command is:

```bash
python scripts/data/prepare_pcb_bench.py \
  --source /path/to/PCB-Bench \
  --output-dir /path/to/eviscale-data
```

The source may be a Git checkout or an extracted archive. A Git checkout must
match the pinned commit. An extracted archive is accepted only when both source
file checksums match. The script performs no network access and never modifies
the upstream checkout.

The generated manifest uses the existing EviScale Task2 dataset contract. Image
URIs remain relative to `Task2-Image-Text-QA_and_CQ_evaluation`; the runtime
configuration points `image_root` at that directory. The script does not copy,
resize, or transform images.

## Deterministic Data Flow

1. Resolve and validate the two pinned upstream JSONL files.
2. Verify their SHA-256 values before parsing records.
3. Parse each non-empty line as one JSON object.
4. Build a source-record index keyed by `<source-key>:<upstream-Id>`.
5. Read exactly 270 unique sample and source mappings from `formal_selection.tsv`.
6. Select records in the frozen identifier-file order.
7. Parse the complete question stem and labeled answer options.
8. Validate that every gold answer names one parsed option.
9. Validate that every referenced image exists below the official Task2 root.
10. Convert records to the existing EviScale Task2 manifest schema.
11. Write the 270-row formal manifest and 100-row Eval manifest atomically.
12. Verify both sample counts, sample-ID digests, and manifest digests.
13. Write a build report containing provenance and checksums only.

Input enumeration order, filesystem order, and JSON key order must not change
the generated manifest.

## Failure Behavior

The command exits non-zero without replacing an existing valid output when any
of the following occurs:

- source checkout commit or source-file checksum mismatch;
- malformed JSONL or duplicate namespaced source identifier;
- missing, duplicate, or unknown locked identifier;
- malformed option labels or a gold answer outside the parsed options;
- missing image or image path escaping the Task2 root;
- output count or frozen digest mismatch.

Errors identify the failed validation and affected source identifier without
printing full dataset records.

## Documentation And Licensing

`data/README.md` will include:

- the official GitHub repository, project page, and OpenReview paper;
- the pinned upstream commit and exact source files;
- PCB-Bench citation text;
- the absence of a standalone upstream LICENSE file at the pinned commit;
- a statement that EviScale does not redistribute PCB-Bench content;
- clone, checkout, preparation, validation, and runtime configuration commands;
- the expected output files and checksum verification behavior.

The root README and experiment reproduction guide will link to this data guide.

## Testing

Tests use synthetic temporary JSONL files and generated synthetic images; no
PCB-Bench content enters test fixtures. Coverage includes:

- correct reconstruction and stable frozen order;
- overlapping numeric IDs across source files;
- missing and duplicate locked IDs;
- source checksum mismatch;
- malformed questions, options, and gold answers;
- missing images and path traversal;
- deterministic output under reordered source records and JSON keys;
- successful loading by the existing Task2 dataset codec;
- build-report provenance without raw question or image content.

The repository-wide test suite and release-hygiene scans must remain green.

## Non-Goals

- Downloading PCB-Bench automatically.
- Redistributing or relicensing PCB-Bench records or images.
- Creating a new dataset or changing upstream annotations.
- Reproducing training, Skill Bank construction, or model outputs.
- Changing the EviScale inference method or Task2 adapter schema.
