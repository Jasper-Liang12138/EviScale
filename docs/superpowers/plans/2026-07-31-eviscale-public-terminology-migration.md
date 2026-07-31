# EviScale Public Terminology Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the public PCB-AHA repository present the EviScale framework and its three canonical stages without changing method behavior, configuration schemas, traces, or the `704cc11` reproduction contract.

**Architecture:** Add one canonical terminology document, rewrite all public narrative surfaces to use it, and publish the curated experiment suite through a canonical `experiments/` path. Legacy identifiers stay only in a clearly marked compatibility mapping and a filesystem compatibility link, so existing scripts and frozen artifacts continue to work.

**Tech Stack:** Markdown, YAML comments and descriptions, Python CLI help text, Git, `pytest`, `rg`.

---

## File Structure

- Create: `docs/TERMINOLOGY.md` - public vocabulary source of truth and legacy mapping.
- Create: `tests/test_public_terminology.py` - protects the README and architecture document from reintroducing unqualified legacy framework/stage names.
- Create: `experiments/` - tracked public experiment suite, moved from the existing user-owned `experiment/` delivery directory.
- Create: `experiment` symlink to `experiments/` - legacy command-path compatibility only.
- Rename: `docs/CCEA_V5.md` to `docs/SHARED_ATOMIC_AUDITING.md` - Stage 2 public description.
- Modify: `README.md`, `pyproject.toml`, `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/BASELINE.md`, `docs/EXPERIMENT_GUIDE.md`, `docs/REPOSITORY_LAYOUT.md`, `docs/repro/REPRODUCING_704CC11.md`, and public experiment README files.
- Modify: `scripts/aha/run_experiment.py` and `scripts/aha/validate_run.py` descriptions only; no runtime behavior or output schema changes.

### Task 1: Establish the Canonical Vocabulary

**Files:**
- Create: `docs/TERMINOLOGY.md`
- Rename: `docs/CCEA_V5.md` to `docs/SHARED_ATOMIC_AUDITING.md`
- Modify: `docs/legacy_source_map.md`

- [ ] **Step 1: Add the canonical EviScale terminology table**

Document exactly these public terms:

```text
Framework: EviScale
Principle: Evidence-Source Test-Time Scaling
Stage 1: Source-Gated Exploration
Stage 2: Shared Atomic Evidence Construction and Auditing
Stage 3: Candidate-Closed Arbitration
Conditional loop: Audit-Constrained Regeneration
Candidate upper bound: Candidate Ceiling (Oracle Upper Bound)
Deployable result: Final Accuracy
```

Define `Candidate-Source Scaling` as the `K_C` axis and `Arbitration-Evidence Scaling` as the `K_E` axis. Define the allowed short form `Shared Atomic Auditing` only after the full Stage 2 name.

- [ ] **Step 2: Add the explicit legacy-to-public compatibility mapping**

Include this table in `docs/TERMINOLOGY.md` and mirror it in `docs/legacy_source_map.md`:

```text
AHA Core -> EviScale implementation
EA / Experience Admission -> Source Admission
SHG -> Source-Isolated Rollouts
CCEA -> Stage 2 and Stage 3 internal implementation label
Candidate Oracle -> Candidate Ceiling (Oracle Upper Bound)
Strict Accuracy -> Final Accuracy
Audit Retry -> Audit-Constrained Regeneration
```

State that implementation identifiers, YAML keys, trace fields, and frozen artifact paths are intentionally unchanged.

- [ ] **Step 3: Rename and rewrite the Stage 2 public document**

Move `docs/CCEA_V5.md` to `docs/SHARED_ATOMIC_AUDITING.md`. Change its title to `Shared Atomic Evidence Construction and Auditing`, use the Stage 2 vocabulary throughout, and add one paragraph stating that `CCEA` is a legacy internal identifier for compatibility with pre-v6 artifacts.

- [ ] **Step 4: Check the terminology document and links**

Run:

```bash
rg -n "CCEA_V5.md|CCEA v5" README.md docs experiments
rg -n "TODO|TBD" docs/TERMINOLOGY.md docs/SHARED_ATOMIC_AUDITING.md
```

Expected: every old document link is updated; no placeholders appear.

- [ ] **Step 5: Commit the vocabulary foundation**

```bash
git add docs/TERMINOLOGY.md docs/SHARED_ATOMIC_AUDITING.md docs/legacy_source_map.md
git rm docs/CCEA_V5.md
git commit -m "docs: establish EviScale public terminology"
```

### Task 2: Migrate Public Framework and Reproduction Documentation

**Files:**
- Modify: `README.md`
- Modify: `AGENTS.md`
- Modify: `docs/ARCHITECTURE.md`
- Modify: `docs/BASELINE.md`
- Modify: `docs/EXPERIMENT_GUIDE.md`
- Modify: `docs/REPOSITORY_LAYOUT.md`
- Modify: `docs/repro/REPRODUCING_704CC11.md`
- Modify: `pyproject.toml`
- Modify: `scripts/aha/run_experiment.py`
- Modify: `scripts/aha/validate_run.py`

- [ ] **Step 1: Rewrite the README public pipeline**

Replace the AHA/EA/SHG/CCEA pipeline presentation with:

```text
EviScale: Evidence-Source Test-Time Scaling
Source-Gated Exploration
-> Shared Atomic Evidence Construction and Auditing
-> Candidate-Closed Arbitration
-> Audit-Constrained Regeneration only after decisive all-candidate invalidation
```

Keep `aha_version`, `ccea_version`, package name `pcb-aha`, and existing command paths unchanged. Link `docs/TERMINOLOGY.md` and `docs/SHARED_ATOMIC_AUDITING.md`.

- [ ] **Step 2: Rewrite architecture and operational docs**

Use the canonical stage names as headings and describe internal names only in a single compatibility note. Replace public metric labels with `Final Accuracy` and `Candidate Ceiling (Oracle Upper Bound)`, while showing legacy JSON keys only in code-oriented examples.

- [ ] **Step 3: Keep the pinned reproduction contract explicit**

In `docs/repro/REPRODUCING_704CC11.md`, state that `704cc11` is the pinned EviScale method commit and that terminology-only commits preserve its algorithm and checksums. Keep all commands and release tag values byte-for-byte unchanged.

- [ ] **Step 4: Update public package and CLI descriptions only**

Change the `pyproject.toml` description and `argparse` descriptions to refer to EviScale. Do not rename `AHA_VERSION`, `CCEA_VERSION`, classes, functions, arguments, result keys, or YAML values.

- [ ] **Step 5: Verify public documentation does not use legacy stage names as headings**

Run:

```bash
rg -n "^(#|##|###).*\b(AHA|EA|SHG|CCEA)\b" README.md docs AGENTS.md
rg -n "AHA Core|Experience Admission|SHG|CCEA" README.md docs/ARCHITECTURE.md docs/BASELINE.md docs/EXPERIMENT_GUIDE.md
```

Expected: no unqualified framework or stage use outside the two compatibility documents.

- [ ] **Step 6: Commit the public documentation migration**

```bash
git add README.md AGENTS.md pyproject.toml docs scripts/aha/run_experiment.py scripts/aha/validate_run.py
git commit -m "docs: present EviScale as the public framework"
```

### Task 3: Publish the Curated Experiment Suite Without Breaking Commands

**Files:**
- Rename: `experiment/` to `experiments/`
- Create: `experiment` symlink to `experiments/`
- Modify: `experiments/README.md`
- Modify: `experiments/PROVENANCE.md`
- Modify: `experiments/PATH_ADAPTATIONS.md`
- Modify: `experiments/manifest.json`
- Modify: public README files under `experiments/`

- [ ] **Step 1: Snapshot the untracked experiment delivery before moving it**

Run:

```bash
find experiment -type f -not -path '*/__pycache__/*' | sort > /tmp/eviscale-experiment-files.txt
git status --short
```

Expected: `experiment/` is the only pre-existing untracked delivery directory; the inventory is retained outside Git for the migration review.

- [ ] **Step 2: Move the public delivery directory and create the compatibility path**

Run:

```bash
mv experiment experiments
ln -s experiments experiment
```

Do not delete experiment files, traces, caches, source snapshots, or archive material. The symlink exists solely for existing scripts and historical commands.

- [ ] **Step 3: Make the experiment landing page paper-facing**

In `experiments/README.md`, use EviScale terminology, separate paper-facing experiments from `archive/`, and map each reported claim to one experiment. Use `Source-Gated Exploration`, `Shared Atomic Auditing`, `Candidate-Closed Arbitration`, `Candidate-Source Scaling`, and `Arbitration-Evidence Scaling` as display labels. Keep underlying file paths and command semantics unchanged.

- [ ] **Step 4: Update provenance and path notes**

In `experiments/PROVENANCE.md`, distinguish frozen EviScale reference material, current paper-facing experiments, and historical prototypes. In `experiments/PATH_ADAPTATIONS.md`, state that `experiment/` is a legacy symlink and new commands must use `experiments/`.

- [ ] **Step 5: Label historical modules without discarding them**

Mark `01_source_grounded_ccea_history` and `99_archive` as historical in their README files and `manifest.json`. Do not claim their results as EviScale v6 reference experiments. Keep recommended paper-facing modules visible.

- [ ] **Step 6: Verify old and new commands resolve to the same files**

Run:

```bash
test -L experiment
test "$(readlink experiment)" = "experiments"
test -f experiments/run_704cc11.sh
test -f experiment/run_704cc11.sh
```

Expected: all commands return exit status 0.

- [ ] **Step 7: Commit the curated experiment suite**

```bash
git add experiments experiment
git commit -m "docs: publish EviScale experiment suite"
```

### Task 4: Add a Regression Check for Public Terminology

**Files:**
- Create: `tests/test_public_terminology.py`

- [ ] **Step 1: Write the failing documentation regression test**

```python
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_readme_uses_eviscale_public_pipeline():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "EviScale" in text
    assert "Source-Gated Exploration" in text
    assert "Shared Atomic Evidence Construction and Auditing" in text
    assert "Candidate-Closed Arbitration" in text


def test_architecture_uses_canonical_public_stage_names():
    text = (ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    for legacy_heading in ("EA Barrier", "SHG Barrier", "CCEA"):
        assert legacy_heading not in text
```

- [ ] **Step 2: Run the test before the migration is complete**

Run:

```bash
pytest tests/test_public_terminology.py -v
```

Expected: the README assertion fails before Task 2 is implemented.

- [ ] **Step 3: Run focused and full verification after the migration**

Run:

```bash
pytest tests/test_public_terminology.py -v
pytest -q
git diff --check
rg -n "CCEA_V5.md" README.md docs experiments
```

Expected: terminology test and existing offline suite pass, the working tree has no whitespace errors, and no stale Stage 2 document links remain.

- [ ] **Step 4: Commit the regression check**

```bash
git add tests/test_public_terminology.py
git commit -m "test: guard EviScale public terminology"
```

### Task 5: Final Repository Review and Publication Handoff

**Files:**
- Verify: `README.md`, `docs/TERMINOLOGY.md`, `docs/SHARED_ATOMIC_AUDITING.md`, `experiments/README.md`, `configs/repro/task2_aha_core_v6_eval100_704cc11.yaml`

- [ ] **Step 1: Check the frozen reproduction config was not changed semantically**

Run:

```bash
git diff 5bf028e -- configs/repro/task2_aha_core_v6_eval100_704cc11.yaml
```

Expected: no output.

- [ ] **Step 2: Check the experiment manifest describes every public module**

Run:

```bash
python experiments/validate_delivery.py
```

Expected: the delivery validator reports no missing required files.

- [ ] **Step 3: Inspect Git state before publishing**

Run:

```bash
git status --short
git log --oneline -5
```

Expected: only intentional terminology migration commits are present; no cache, credential, trace, or generated data is staged.

- [ ] **Step 4: Push only after explicit publication approval**

```bash
git push origin main
```

Expected: remote `main` advances with the terminology-only migration commits.

