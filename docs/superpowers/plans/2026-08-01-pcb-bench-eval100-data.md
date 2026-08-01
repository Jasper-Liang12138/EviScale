# PCB-Bench Eval100 Data Preparation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a deterministic, license-conservative workflow that reconstructs the exact EviScale Eval100 manifest from the pinned official PCB-Bench checkout without redistributing upstream records or images.

**Architecture:** A standalone standard-library preparation module validates pinned source files, selects a frozen list of namespaced upstream IDs, converts records into the existing Task2 manifest contract, and verifies frozen digests. Repository metadata records provenance and checksums; synthetic tests exercise the converter and existing Task2 codec without embedding PCB-Bench content.

**Tech Stack:** Python 3.10+ standard library, JSON/JSONL, SHA-256, pytest, existing `eviscale.adapters.task2.codec`.

---

## File Structure

- Create `data/README.md`: upstream attribution, license caveat, preparation instructions, and citation.
- Create `data/pcb_bench_source.json`: official URL, pinned commit, source paths, and citation URLs.
- Create `data/eval100_selection.tsv`: exactly 100 canonical sample ID, split, and namespaced upstream ID mappings in frozen output order.
- Create `data/checksums.json`: source hashes and frozen output digests.
- Create `scripts/data/prepare_pcb_bench.py`: validation, conversion, atomic output, and build report.
- Create `tests/data/test_prepare_pcb_bench.py`: synthetic behavioral and adapter-compatibility tests.
- Modify `README.md`: link the public data preparation guide.
- Modify `experiments/01_main_method_comparison/docs/RUNNING_GUIDE.md`: replace vague dataset access text with the deterministic preparation command.

### Task 1: Freeze Upstream Provenance And Eval100 Identity

**Files:**
- Create: `data/pcb_bench_source.json`
- Create: `data/eval100_selection.tsv`
- Create: `data/checksums.json`

- [ ] **Step 1: Recover the canonical Eval100 source identities**

Read the formal `task2_seed13_170_50_50.jsonl` artifact without modifying it.
Match each `val` and `test` record to the pinned upstream source using the full
question, gold option, and image path. Emit tab-separated mappings in canonical
manifest order using:

```text
<sample_id>\t<val-or-test>\tcomponent:<upstream-Id>
<sample_id>\t<val-or-test>\trouting:<upstream-Id>
```

Require exactly 100 unique matches and verify the existing locked sample-ID
digest:

```text
92824695488a386f614d2eae9c48cb521d532de1101ff466448352581594a26b
```

- [ ] **Step 2: Record the pinned source metadata**

Write `data/pcb_bench_source.json` with these exact source constraints:

```json
{
  "repository": "https://github.com/digailab/PCB-Bench.git",
  "commit": "7a4e48505c3f80b107dd798ee9ff71898886f4a9",
  "task_root": "Task2-Image-Text-QA_and_CQ_evaluation",
  "sources": {
    "component": "data/processed/Image-Text-Common-Basic-Component-Recognition_334_multiple_choice_en.jsonl",
    "routing": "data/processed/Image-Text_CQ_Routing_Easy_Trace-Type-Identification_11.jsonl"
  },
  "project_page": "https://digailab.github.io/PCB-Bench/",
  "paper": "https://openreview.net/forum?id=Q5QLu7XTWx"
}
```

- [ ] **Step 3: Record source and output checksum contracts**

Write `data/checksums.json` with source SHA-256 values:

```text
component = 4566ff8e44f502a89da45234b6fd253454460b9d5ea39e42edaffc6c5bddcfca
routing   = aa92e723b1ba7d0b44e105ec9051c168ce63dbe97a5caff767d754a1f81f106f
```

Also record the computed SHA-256 of `eval100_selection.tsv`, the generated
sample-ID sequence, and canonical JSONL output. Do not record machine paths.

- [ ] **Step 4: Validate frozen metadata**

Run a short read-only validation that JSON files parse, the selection file has
100 unique sample IDs and 100 unique source IDs, every split is `val` or `test`,
and every digest is lowercase hexadecimal.

- [ ] **Step 5: Commit the frozen identity contract**

```bash
git add data/pcb_bench_source.json data/eval100_selection.tsv data/checksums.json
git commit -m "data: freeze PCB-Bench Eval100 identity"
```

### Task 2: Build The Deterministic Converter With TDD

**Files:**
- Create: `scripts/data/prepare_pcb_bench.py`
- Create: `tests/data/test_prepare_pcb_bench.py`

- [ ] **Step 1: Write failing happy-path and namespace tests**

Create synthetic component and routing JSONL files whose numeric IDs overlap.
Test that `prepare_dataset(...)` selects namespaced IDs in lock-file order,
parses labeled options, preserves the gold option, and emits image URIs relative
to the Task2 root.

- [ ] **Step 2: Run tests and verify the module is missing**

```bash
PYTHONPATH=. pytest tests/data/test_prepare_pcb_bench.py -q
```

Expected: collection fails because `scripts.data.prepare_pcb_bench` does not
exist.

- [ ] **Step 3: Implement source loading and option parsing**

Implement these focused interfaces:

```python
def sha256_file(path: Path) -> str: ...
def read_selection(path: Path, expected_count: int = 100) -> list[Selection]: ...
def load_source_records(path: Path, source_key: str) -> dict[str, dict[str, Any]]: ...
def parse_question(value: str) -> tuple[str, list[dict[str, str]]]: ...
def convert_record(selection: Selection, record: Mapping[str, Any], task_root: Path) -> dict[str, Any]: ...
```

Define `Selection(sample_id: str, split: str, source_id: str)`. The output row contains `sample_id`, `task`, `question`, `options`,
`gold_answer`, `split`, `media_assets`, and source provenance metadata. Generated
sample IDs and splits come from the frozen selection; source IDs are metadata,
not replacements for public sample IDs.

- [ ] **Step 4: Implement preparation and atomic writes**

Implement:

```python
def prepare_dataset(
    source_root: Path,
    output_path: Path,
    metadata_root: Path,
    *,
    verify_frozen_output: bool = True,
) -> dict[str, Any]: ...
```

Validate source hashes before parsing, require every selected source ID exactly once,
verify image containment/existence, serialize JSON with stable separators and
key order, write through a temporary sibling file, and replace the destination
only after all frozen digests pass. Write `<output>.build.json` with hashes,
counts, source commit status, and no raw question text.

- [ ] **Step 5: Verify happy-path tests pass**

```bash
PYTHONPATH=. pytest tests/data/test_prepare_pcb_bench.py -q
```

Expected: the initial reconstruction tests pass.

- [ ] **Step 6: Add failing validation tests**

Add separate tests for source checksum mismatch, duplicate and unknown locked
IDs, malformed option labels, gold answers outside options, missing images,
path traversal, reordered source records, build-report sanitization, and loading
the result through `Task2DatasetCodec`.

- [ ] **Step 7: Implement minimal validation behavior**

Raise `ValueError` with source ID and validation category, never full record
content. Reject image paths outside the pinned Task2 root. Synthetic tests use
temporary metadata and checksum files rather than bypassing validation.

- [ ] **Step 8: Run converter tests**

```bash
PYTHONPATH=. pytest tests/data/test_prepare_pcb_bench.py -q
```

Expected: all converter and adapter-compatibility tests pass.

- [ ] **Step 9: Commit converter and tests**

```bash
git add scripts/data/prepare_pcb_bench.py tests/data/test_prepare_pcb_bench.py
git commit -m "feat: add deterministic PCB-Bench Eval100 preparation"
```

### Task 3: Document The Public Data Workflow

**Files:**
- Create: `data/README.md`
- Modify: `README.md`
- Modify: `experiments/01_main_method_comparison/docs/RUNNING_GUIDE.md`
- Modify: `experiments/01_main_method_comparison/configs/experiments.yaml`

- [ ] **Step 1: Write the data guide**

Document clone and checkout commands, the preparation command, expected source
paths, checksum behavior, output paths, `image_root` configuration, official
citation, project and paper links, and the no-redistribution policy. State that
the pinned official commit has no standalone LICENSE file.

- [ ] **Step 2: Link the data guide from public entry points**

Add a concise `Data Preparation` section to the root README and replace the
main-comparison guide's generic dataset instructions with a link to
`data/README.md` and the deterministic command.

Correct `locked_sample_ids_sha256` in the main-comparison configuration to the
verified 100-row formal Eval100 digest:

```text
92824695488a386f614d2eae9c48cb521d532de1101ff466448352581594a26b
```

- [ ] **Step 3: Add release-hygiene assertions**

Extend `tests/data/test_prepare_pcb_bench.py` to assert that public data metadata
contains the official URL and commit, contains no `/work/home` or `/Users/`
paths, and that no raw images or upstream JSONL files are tracked below `data/`.

- [ ] **Step 4: Run documentation and hygiene tests**

```bash
PYTHONPATH=. pytest tests/data/test_prepare_pcb_bench.py experiments/01_main_method_comparison/tests/test_release_hygiene.py -q
```

Expected: all tests pass.

- [ ] **Step 5: Commit documentation**

```bash
git add data/README.md README.md experiments/01_main_method_comparison/docs/RUNNING_GUIDE.md experiments/01_main_method_comparison/configs/experiments.yaml tests/data/test_prepare_pcb_bench.py
git commit -m "docs: add PCB-Bench data preparation guide"
```

### Task 4: Verify Against Official And Canonical Inputs

**Files:**
- No production file changes expected.

- [ ] **Step 1: Run the converter on the pinned official checkout**

```bash
python scripts/data/prepare_pcb_bench.py \
  --source /private/tmp/pcb-bench-official \
  --output /private/tmp/eviscale-task2-eval100.jsonl
```

Expected: 100 rows, frozen manifest digest match, and a sanitized build report.

- [ ] **Step 2: Validate adapter compatibility**

Load the generated manifest with `Task2DatasetCodec`, require 100 problems, and
compare sample IDs, questions, options, gold answers, splits, and image URIs
against the read-only canonical formal manifest.

- [ ] **Step 3: Run focused and complete test suites**

```bash
PYTHONPATH=. pytest tests/data experiments/01_main_method_comparison/tests -q
PYTHONPATH=. pytest -q
git diff --check
```

Expected: focused tests and the repository-wide suite pass with no whitespace
errors.

- [ ] **Step 4: Audit the delivery tree**

```bash
git ls-files data scripts/data tests/data
git grep -nE '/work/home|/Users/jasper|sk-or-v1-' -- data scripts/data tests/data README.md
```

Expected: only metadata, source IDs, code, tests, and documentation are tracked;
the private-path and credential scan returns no findings.

- [ ] **Step 5: Commit any verification-only corrections**

If verification required a correction, commit only that correction with a
specific message. Otherwise create no empty commit.

### Task 5: Push The Reviewed Delivery

**Files:**
- No file changes.

- [ ] **Step 1: Confirm clean synchronized history**

```bash
git status -sb
git log --oneline origin/main..HEAD
```

Expected: clean worktree and only the reviewed data-delivery commits ahead.

- [ ] **Step 2: Push main**

```bash
git push origin main
```

- [ ] **Step 3: Verify remote commit**

```bash
git rev-parse HEAD
git rev-parse origin/main
```

Expected: both hashes are identical.
