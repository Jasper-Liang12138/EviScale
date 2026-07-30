# EviScale Five-Method Reproduction Package Design

## Purpose

Create a paper-facing, self-contained reproduction package for the primary
non-statistical experiments. A reader must be able to prepare PCB-Bench CQ,
validate the environment, inspect the full experiment matrix, perform a
no-cost dry run, execute or resume jobs, and aggregate final accuracy.

This is a reproducibility release, not an archive of the internal campaign
controllers, recovery scripts, or generated artifacts.

## Frozen Experiment Matrix

The public configuration contains:

- Models:
  - Qwen3-VL 30B-A3B
  - Qwen3-VL 8B
  - GPT-5-nano
  - Gemini-2.5-Flash-Lite
- Methods:
  - Graph of Thoughts
  - Self-Refine
  - RankedVotingSC
  - Debate-or-Vote
  - EviScale
- Matched seeds: `213`, `313`, `413`, `613`, and `713`
- Evaluation set: the locked 100-question PCB-Bench CQ split

The matrix contains exactly `4 × 5 × 5 = 100` seed-level jobs. Public
configuration records the exact verified provider model identifiers rather
than relying on display names.

## Naming

All public code, configuration, command output, and documentation use the name
**EviScale**. The complete deployable method may be called
**EviScale-Full** when it must be distinguished from an analytical variant.
Legacy method names are not exposed in the release package.

New release-only Python code uses the `eviscale_repro` namespace. Portable
import and path changes are allowed, but they must not alter method behavior.

## Repository Placement

- Repository: `Jasper-Liang12138/PCB-AHA`
- Base branch: `main`
- Branch: `release/eviscale-5methods-reproduction`
- New top-level directory: `EviScale_5methods_experiments/`

The new directory is self-contained and does not modify existing main-branch
method behavior.

## Package Layout

```text
EviScale_5methods_experiments/
├── README.md
├── LICENSE
├── CITATION.cff
├── THIRD_PARTY_NOTICES.md
├── requirements.txt
├── .env.example
├── configs/
│   ├── models.yaml
│   ├── experiments.yaml
│   └── paths.example.yaml
├── eviscale_repro/
│   ├── __init__.py
│   ├── common/
│   │   ├── client.py
│   │   ├── data.py
│   │   ├── parsing.py
│   │   ├── records.py
│   │   └── usage.py
│   └── methods/
│       ├── eviscale/
│       ├── graph_of_thoughts/
│       ├── self_refine/
│       ├── ranked_voting_sc/
│       └── debate_or_vote/
├── scripts/
│   ├── validate_environment.py
│   ├── validate_dataset.py
│   ├── plan_experiments.py
│   ├── run_experiment.py
│   └── aggregate_results.py
├── docs/
│   ├── RUNNING_GUIDE.md
│   ├── METHOD_DETAILS.md
│   ├── REPRODUCIBILITY.md
│   ├── RESULT_FORMAT.md
│   └── SOURCE_MANIFEST.json
├── examples/
│   └── smoke_input.example.json
├── tests/
│   ├── test_answer_parser.py
│   ├── test_configs.py
│   ├── test_matrix.py
│   ├── test_method_contracts.py
│   └── test_smoke.py
└── outputs/
    └── .gitkeep
```

## Source Preservation and Provenance

The package is assembled from the final source files used by the experiments.
For each copied implementation file, `SOURCE_MANIFEST.json` records:

- source repository commit;
- source-relative and release-relative paths;
- SHA-256 digest before release-only import/path changes;
- release-file SHA-256 digest;
- why the file is required.

Prompts, iteration counts, candidate counts, temperatures, answer contracts,
debate/voting behavior, refinement behavior, and parsing rules are frozen
scientific parameters. Only imports, portable paths, public naming,
configuration loading, and documentation may change.

`THIRD_PARTY_NOTICES.md` records each baseline's paper citation,
implementation provenance, and applicable license.

## Configuration

`configs/models.yaml` contains the four exact provider model identifiers and
request settings. `configs/experiments.yaml` contains the five methods, five
seeds, evaluation limit, schema version, and frozen per-method parameters.
`configs/paths.example.yaml` contains portable examples only.

Secrets are supplied through environment variables. `.env.example` contains
variable names and explanations but no real values. Credentials are never
printed in logs, manifests, exceptions, or dry-run output.

## Dataset Policy

PCB-Bench CQ data and images are not redistributed. The English guide explains:

- how to obtain the dataset;
- the expected local directory structure;
- required question, option, answer, and image fields;
- how to configure a local dataset path;
- how to validate the locked 100-question evaluation index.

Only a schema-level synthetic smoke example may be included. Dataset validation
performs no model API calls.

## Execution Interface

The package exposes:

1. `validate_environment.py` for dependency and configuration checks.
2. `validate_dataset.py` for local dataset and evaluation-index checks.
3. `plan_experiments.py` for a no-cost matrix expansion. The standard
   configuration must report exactly 100 unique jobs.
4. `run_experiment.py` for one selected job or the configured matrix, with
   explicit concurrency and `--resume`.
5. `aggregate_results.py` for output validation and matched-seed accuracy.

Paid inference is never the default action. The quick start ends with
validation and dry-run planning. Any external inference requires an explicit
run command.

Job-level concurrency is configurable and conservative by default. Internal
method concurrency and call structure remain frozen. Resume skips only samples
with valid terminal records and never treats partial output as complete.

## Output Contract

Each job writes a portable method/model/seed directory containing:

- `run_manifest.json`: model, method, seed, configuration and dataset digests,
  code version, and terminal status;
- `predictions.jsonl`: one terminal record per evaluated sample;
- `trace.jsonl`: method-stage records needed to audit the final answer;
- `usage.json`: provider-reported tokens and cost when available;
- `metrics.json`: processed, valid, skipped, parse-failure, correct, and
  accuracy counts.

Aggregation rejects duplicate sample IDs, incomplete 100-question runs,
configuration mismatches, and mixed model/method provenance.

## English Documentation

All release documentation is English only.

`README.md` provides the project overview and shortest no-cost validation path.
`docs/RUNNING_GUIDE.md` covers:

1. prerequisites and environment creation;
2. installation;
3. API environment-variable setup;
4. dataset preparation and validation;
5. no-cost dry run;
6. one-sample and one-job commands;
7. the complete 100-job matrix;
8. concurrency and cost cautions;
9. interruption and resume behavior;
10. result validation and aggregation;
11. output structure;
12. troubleshooting without exposing credentials.

## Security and Repository Hygiene

The release excludes:

- API keys, tokens, proxy credentials, and private endpoints;
- real `.env` files;
- campaign logs, PID/lease files, status files, and repair records;
- caches, virtual environments, and generated outputs;
- benchmark data and images;
- large intermediate artifacts;
- personal or server-specific absolute paths;
- provider responses containing account metadata.

Tracked files and branch history are scanned for credential patterns, private
paths, unexpected binaries, and generated output before push.

## Verification

Before push:

1. Install in a fresh Python environment.
2. Run the complete offline test suite.
3. Validate the synthetic dataset example.
4. Confirm dry-run expansion produces exactly 100 unique jobs.
5. Confirm all five method contracts load without an API call.
6. Verify frozen prompt and method-parameter digests.
7. Test output and resume behavior using mocked provider responses.
8. Scan tracked files and branch history for secrets and absolute paths.
9. Confirm that no existing core file changed unintentionally.

Paid smoke inference is optional and is not part of the default verification
gate.

## Git Strategy

The branch uses four reviewable commits:

1. `docs: add five-method reproduction package design`
2. `feat: add EviScale five-method reproduction package`
3. `docs: add English reproduction and running guides`
4. `test: validate release package and secret hygiene`

Only the release branch is pushed. No pull request is created unless requested
later. Commit metadata uses `KekeLI0 <kli800@connect.hkust-gz.edu.cn>`.
Authentication is handled by an authorized GitHub connection or a local
browser-based GitHub credential flow; credentials never enter the repository
or conversation.

## Acceptance Criteria

The work is complete when:

- the new directory is self-contained;
- the public matrix is exactly four models, five methods, and five seeds;
- all public naming uses EviScale;
- the dataset is documented but not redistributed;
- a reader can install, validate, dry-run, execute, resume, and aggregate using
  the English guide;
- all offline verification and security checks pass;
- all four commits exist on the release branch; and
- the release branch is visible in the private GitHub repository.
