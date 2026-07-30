# EviScale Five-Method Reproduction Package Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and publish an English-only, self-contained reproduction package for the paper's four-model, five-method, five-seed PCB-Bench CQ experiments.

**Architecture:** A release-only `EviScale_5methods_experiments/` directory owns portable configuration, dataset validation, provider transport, frozen method adapters, job execution, resume-safe records, aggregation, provenance, and documentation. Each method implements the same adapter contract while preserving its frozen prompts, call graph, sampling parameters, and parser behavior. Offline tests exercise configuration, the 100-job matrix, method contracts, mocked execution, resume, aggregation, provenance, and secret hygiene without making paid API calls.

**Tech Stack:** Python 3.10+, PyYAML, Requests, Pillow, pytest, JSON/JSONL, GitHub CLI.

## Global Constraints

- Public models are exactly Qwen3-VL 30B-A3B, Qwen3-VL 8B, GPT-5-nano, and Gemini-2.5-Flash-Lite.
- Public methods are exactly Graph of Thoughts, Self-Refine, RankedVotingSC, Debate-or-Vote, and EviScale.
- Matched seeds are exactly `213`, `313`, `413`, `613`, and `713`.
- The locked evaluation set contains exactly 100 PCB-Bench CQ questions.
- The standard matrix contains exactly 100 unique seed-level jobs.
- All public naming uses EviScale; legacy project naming is excluded from release code and documentation.
- Prompts, call counts, candidate counts, temperatures, refinement/debate/voting logic, answer contracts, and parsers are frozen scientific parameters.
- Dataset files, images, credentials, generated results, campaign state, private endpoints, and absolute machine paths are not distributed.
- Paid inference is never a default validation or quick-start action.
- Documentation and command output are English only.
- The package root is `EviScale_5methods_experiments/`.

---

### Task 1: Package Contracts, Configuration, and Matrix

**Files:**
- Create: `EviScale_5methods_experiments/eviscale_repro/__init__.py`
- Create: `EviScale_5methods_experiments/eviscale_repro/common/config.py`
- Create: `EviScale_5methods_experiments/eviscale_repro/common/data.py`
- Create: `EviScale_5methods_experiments/eviscale_repro/common/parsing.py`
- Create: `EviScale_5methods_experiments/eviscale_repro/common/records.py`
- Create: `EviScale_5methods_experiments/configs/models.yaml`
- Create: `EviScale_5methods_experiments/configs/experiments.yaml`
- Create: `EviScale_5methods_experiments/configs/paths.example.yaml`
- Create: `EviScale_5methods_experiments/examples/smoke_input.example.json`
- Test: `EviScale_5methods_experiments/tests/test_answer_parser.py`
- Test: `EviScale_5methods_experiments/tests/test_configs.py`
- Test: `EviScale_5methods_experiments/tests/test_matrix.py`

**Interfaces:**
- Consumes: YAML release configuration and local PCB-Bench CQ JSON/JSONL.
- Produces: `ReleaseConfig`, `JobSpec`, `Sample`, `TerminalRecord`, `load_release_config(root: Path) -> ReleaseConfig`, `expand_matrix(config: ReleaseConfig) -> tuple[JobSpec, ...]`, `load_samples(path: Path, image_root: Path) -> tuple[Sample, ...]`, and `parse_answer(text: str, option_count: int) -> str | None`.

- [ ] **Step 1: Write failing configuration, parser, and matrix tests**

  Assert the exact four provider IDs, five public method IDs, five matched seeds, 100 unique jobs, deterministic job IDs, four- and five-option parsing, malformed-answer rejection, and absence of credentials or absolute paths.

- [ ] **Step 2: Run tests and verify the missing-package failure**

  Run: `python -m pytest EviScale_5methods_experiments/tests/test_answer_parser.py EviScale_5methods_experiments/tests/test_configs.py EviScale_5methods_experiments/tests/test_matrix.py -q`

  Expected: collection fails because `eviscale_repro` is not implemented.

- [ ] **Step 3: Implement minimal immutable contracts and loaders**

  Use frozen dataclasses, canonical public identifiers, strict YAML type checks, deterministic matrix ordering, relative path validation, duplicate job rejection, locked 100-sample validation, and structured terminal records.

- [ ] **Step 4: Run the three tests**

  Run the command from Step 2.

  Expected: all tests pass without network or model calls.

- [ ] **Step 5: Commit**

  ```bash
  git add EviScale_5methods_experiments
  git commit -m "feat: add EviScale five-method reproduction package"
  ```

### Task 2: Provider Transport and Frozen Method Adapters

**Files:**
- Create: `EviScale_5methods_experiments/eviscale_repro/common/client.py`
- Create: `EviScale_5methods_experiments/eviscale_repro/common/usage.py`
- Create: `EviScale_5methods_experiments/eviscale_repro/methods/base.py`
- Create: `EviScale_5methods_experiments/eviscale_repro/methods/eviscale/__init__.py`
- Create: `EviScale_5methods_experiments/eviscale_repro/methods/graph_of_thoughts/__init__.py`
- Create: `EviScale_5methods_experiments/eviscale_repro/methods/self_refine/__init__.py`
- Create: `EviScale_5methods_experiments/eviscale_repro/methods/ranked_voting_sc/__init__.py`
- Create: `EviScale_5methods_experiments/eviscale_repro/methods/debate_or_vote/__init__.py`
- Test: `EviScale_5methods_experiments/tests/test_method_contracts.py`

**Interfaces:**
- Consumes: `Sample`, `JobSpec`, injected `ModelClient.generate(...)`, and method-specific frozen configuration.
- Produces: `MethodResult`, `MethodAdapter.run(sample, client, seed) -> MethodResult`, `get_method(method_id: str) -> MethodAdapter`, and provider-reported `Usage`.

- [ ] **Step 1: Write failing adapter-contract tests**

  Use a scripted fake client to assert exact logical call counts, stage ordering, request parameters, deterministic derived seeds, final-answer parsing, trace structure, and usage accumulation for all five methods.

- [ ] **Step 2: Run the contract tests and verify failure**

  Run: `python -m pytest EviScale_5methods_experiments/tests/test_method_contracts.py -q`

  Expected: failure because the transport and adapters do not exist.

- [ ] **Step 3: Implement the strict provider client**

  Support image data URLs, environment-only API keys, retryable HTTP failures, returned-model validation, usage capture, injectable sessions, and sanitized exceptions that never contain credentials or response account metadata.

- [ ] **Step 4: Port the five frozen method adapters**

  Preserve the source prompts and scientific parameters from the verified experiment implementations. Restrict changes to imports, portable paths, dependency injection, public EviScale naming, and the common result contract.

- [ ] **Step 5: Run contract and parser tests**

  Run: `python -m pytest EviScale_5methods_experiments/tests/test_method_contracts.py EviScale_5methods_experiments/tests/test_answer_parser.py -q`

  Expected: all tests pass with the fake client and no network access.

### Task 3: Execution, Resume, Validation, and Aggregation

**Files:**
- Create: `EviScale_5methods_experiments/eviscale_repro/runner.py`
- Create: `EviScale_5methods_experiments/eviscale_repro/aggregate.py`
- Create: `EviScale_5methods_experiments/scripts/validate_environment.py`
- Create: `EviScale_5methods_experiments/scripts/validate_dataset.py`
- Create: `EviScale_5methods_experiments/scripts/plan_experiments.py`
- Create: `EviScale_5methods_experiments/scripts/run_experiment.py`
- Create: `EviScale_5methods_experiments/scripts/aggregate_results.py`
- Create: `EviScale_5methods_experiments/outputs/.gitkeep`
- Test: `EviScale_5methods_experiments/tests/test_smoke.py`

**Interfaces:**
- Consumes: release configuration, one or more `JobSpec` values, validated samples, and an injected method/client factory.
- Produces: `run_manifest.json`, `predictions.jsonl`, `trace.jsonl`, `usage.json`, `metrics.json`, and matched-seed aggregate JSON/CSV.

- [ ] **Step 1: Write failing mocked smoke and resume tests**

  Assert one complete synthetic job, one terminal record per sample, atomic append behavior, valid-record resume skipping, partial-record rerun, duplicate rejection, incomplete-100 aggregation rejection, and accuracy aggregation for a complete mock run.

- [ ] **Step 2: Run the smoke tests and verify failure**

  Run: `python -m pytest EviScale_5methods_experiments/tests/test_smoke.py -q`

  Expected: failure because runner and aggregation modules are missing.

- [ ] **Step 3: Implement runner and CLI entry points**

  Add explicit `--method`, `--model`, `--seed`, `--workers`, `--resume`, and `--dry-run` controls. Keep paid inference behind an explicit command and make environment/dataset/matrix checks the default documented workflow.

- [ ] **Step 4: Implement strict aggregation**

  Reject mixed provenance, duplicates, configuration digests that differ from the run manifest, and jobs with other than 100 terminal sample records. Emit per-seed accuracy and matched-seed mean/std summaries.

- [ ] **Step 5: Run all package tests and offline commands**

  ```bash
  python -m pytest EviScale_5methods_experiments/tests -q
  python EviScale_5methods_experiments/scripts/validate_dataset.py --dataset EviScale_5methods_experiments/examples/smoke_input.example.json --image-root EviScale_5methods_experiments/examples --allow-synthetic
  python EviScale_5methods_experiments/scripts/plan_experiments.py --root EviScale_5methods_experiments
  ```

  Expected: tests pass, the synthetic dataset validates, and the planner reports 100 unique jobs.

### Task 4: English Documentation, Licensing, and Provenance

**Files:**
- Create: `EviScale_5methods_experiments/README.md`
- Create: `EviScale_5methods_experiments/LICENSE`
- Create: `EviScale_5methods_experiments/CITATION.cff`
- Create: `EviScale_5methods_experiments/THIRD_PARTY_NOTICES.md`
- Create: `EviScale_5methods_experiments/.env.example`
- Create: `EviScale_5methods_experiments/requirements.txt`
- Create: `EviScale_5methods_experiments/docs/RUNNING_GUIDE.md`
- Create: `EviScale_5methods_experiments/docs/METHOD_DETAILS.md`
- Create: `EviScale_5methods_experiments/docs/REPRODUCIBILITY.md`
- Create: `EviScale_5methods_experiments/docs/RESULT_FORMAT.md`
- Create: `EviScale_5methods_experiments/docs/SOURCE_MANIFEST.json`
- Test: `EviScale_5methods_experiments/tests/test_release_hygiene.py`

**Interfaces:**
- Consumes: verified upstream paths, commits, and SHA-256 values.
- Produces: an English running guide, MIT license, preserved third-party notices, citation metadata, and machine-readable source provenance.

- [ ] **Step 1: Write failing documentation and hygiene tests**

  Assert the required files exist; the guide contains install, environment, dataset, dry-run, one-job, full-matrix, concurrency/cost, resume, aggregation, output, and troubleshooting sections; the manifest covers every method; and tracked release text contains no credential pattern, private endpoint, legacy public method name, or personal/server absolute path.

- [ ] **Step 2: Run the hygiene test and verify failure**

  Run: `python -m pytest EviScale_5methods_experiments/tests/test_release_hygiene.py -q`

  Expected: failure because the release documents do not exist.

- [ ] **Step 3: Add MIT and third-party notices**

  License original EviScale release code under MIT. Preserve the Graph of Thoughts BSD-3-Clause notice and all other applicable upstream notices without relicensing third-party files.

- [ ] **Step 4: Write all English documentation and provenance**

  Document the locked 4×5×5 experiment matrix, non-redistributed dataset setup, no-cost validation path, explicit paid commands, expected output schemas, and exact source commits/digests.

- [ ] **Step 5: Run documentation and full offline tests**

  Run: `python -m pytest EviScale_5methods_experiments/tests -q`

  Expected: all tests pass.

- [ ] **Step 6: Commit**

  ```bash
  git add EviScale_5methods_experiments
  git commit -m "docs: add English reproduction and running guides"
  ```

### Task 5: Security Gate, Final Commit, and GitHub Push

**Files:**
- Modify: `EviScale_5methods_experiments/tests/test_release_hygiene.py`
- Create: `EviScale_5methods_experiments/scripts/build_anonymous_supplement.py`

**Interfaces:**
- Consumes: the complete tracked release directory.
- Produces: a verified public branch and an optional anonymized AAAI code-supplement ZIP outside the tracked tree.

- [ ] **Step 1: Add failing anonymous-package and history-scan tests**

  Assert that an anonymous ZIP excludes `.git`, author names, email addresses, repository URLs, machine paths, credentials, generated outputs, datasets, and non-anonymous copyright holders while retaining runnable source and instructions.

- [ ] **Step 2: Run the new tests and verify failure**

  Run: `python -m pytest EviScale_5methods_experiments/tests/test_release_hygiene.py -q`

  Expected: failure because the anonymous packager is missing.

- [ ] **Step 3: Implement deterministic anonymous packaging**

  Build outside the repository into a caller-selected output path, rewrite only release metadata required for anonymity, and emit a SHA-256 checksum without changing tracked public files.

- [ ] **Step 4: Run the complete verification gate**

  ```bash
  python -m pytest EviScale_5methods_experiments/tests -q
  python EviScale_5methods_experiments/scripts/validate_dataset.py --dataset EviScale_5methods_experiments/examples/smoke_input.example.json --image-root EviScale_5methods_experiments/examples --allow-synthetic
  python EviScale_5methods_experiments/scripts/plan_experiments.py --root EviScale_5methods_experiments
  git diff --check
  git status --short
  ```

  Expected: tests pass, validation passes, matrix is exactly 100 jobs, no whitespace errors, and only intended release files are changed.

- [ ] **Step 5: Scan tracked files and branch history**

  Search for OpenRouter-style keys, generic secret assignments, private IPs/endpoints, `/work/home`, `/Users/`, legacy public method naming, binary artifacts, datasets, and generated results. Investigate every match before proceeding.

- [ ] **Step 6: Commit the verification additions**

  ```bash
  git add EviScale_5methods_experiments
  git commit -m "test: validate release package and secret hygiene"
  ```

- [ ] **Step 7: Configure the GitHub remote and push only the release branch**

  ```bash
  git remote add github https://github.com/Jasper-Liang12138/PCB-AHA.git
  git push -u github release/eviscale-5methods-reproduction
  ```

  Expected: the remote branch exists and points at the verified local HEAD. Do not open a pull request unless separately requested.
