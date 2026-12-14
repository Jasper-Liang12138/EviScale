# Reproducing EviScale

Run commands from the repository root. Python 3.10+ is required; Python 3.11 is
recommended for development. API runs incur provider charges. Offline checks
make no model calls. No service credential or dataset is bundled.

## 1. Install and check the source

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[task2,dev]'
python -m pytest -q
python scripts/release/check_public_release.py
```

For the PCB adapter, install the Stanza English resources before model runs:

```bash
python -c "import stanza; stanza.download('en')"
```

The runtime disables automatic Stanza downloads. Preserve the resource version
alongside package versions; the initial resource download requires network access.

For figure regeneration install `numpy matplotlib` separately. Record
`python -m pip freeze` with run artifacts. Version ranges in pyproject.toml are
compatibility declarations, not the original historical environment lock.

## 2. Prepare the frozen questions

Follow [data/README.md](../data/README.md) to acquire the pinned PCB-Bench
checkout and reconstruct both manifests with checksum verification. The core
uses `task2_formal_270.jsonl` (170 source + 100 evaluation questions); comparison
baselines use `task2_eval100.jsonl`. Evaluation identity is the full image,
normalized question stem and choices (independent of choice order), not the
image alone. The split is question-disjoint; do not describe it as image-disjoint.

## 3. Supply or rebuild the external artifacts

Required: the matching Skill Bank, representation/signature cache, manifest,
and image root. Exact historical replay also requires original completed
source traces. See [ARTIFACT_AVAILABILITY.md](ARTIFACT_AVAILABILITY.md).

A current Skill Bank can be built with:

```bash
mkdir -p configs/local
cp configs/examples/skill_bank.yaml configs/local/skill_bank.yaml
# Edit every absolute path, then configure your own API credential:
export OPENROUTER_API_KEY='your-key'
python scripts/aha/build_skill_bank.py \
  --builder task2.simple_kimi_v1 --config configs/local/skill_bank.yaml
```

This calls the Kimi model configured in the example. A new induction run is not
a byte-identical replacement for the paper's 43 historical cards. The public
package does not yet supply a verified independent recipe for regenerating
the historical signature cache; obtain the matching artifact before claiming
exact end-to-end reproduction. Do not substitute evaluation labels into Bank
construction or any inference input.

## 4. Smoke5, then Eval100

```bash
cp configs/examples/task2_smoke5.yaml configs/local/smoke5.yaml
cp configs/examples/task2_eval100.yaml configs/local/eval100.yaml
# Edit all paths, model identifier, and unique run IDs in these files.
python scripts/aha/check_environment.py --config configs/local/smoke5.yaml
python scripts/aha/run_experiment.py --config configs/local/smoke5.yaml
```

Inspect status, failures, resolved config and trace before proceeding. Use a
clean tagged release commit for formal runs; local configs are ignored by Git.

```bash
python scripts/aha/run_experiment.py --config configs/local/eval100.yaml
# Only when resuming the same immutable configuration:
python scripts/aha/run_experiment.py --config configs/local/eval100.yaml --resume
python scripts/aha/validate_run.py --help
```

Keep output directories external and unique. A COMPLETE_WITH_SKIPS result is
incomplete. Report strict correct/requested accuracy alongside valid-output
accuracy, requested and successful counts, parse failures and abstentions.
Never silently remove failed requests from the denominator.

## 5. Paper experiments

[experiments/manifest.json](../experiments/manifest.json) maps claims to scripts,
inputs and outputs. Start at [experiments/README.md](../experiments/README.md)
and follow the individual guide; some historical scripts retain laboratory
paths that must be overridden with their explicit CLI arguments. Do not run a
historical default against an unrelated trace. Preserve seed, SHA-256 hashes,
model/provider identifiers, actual usage and completion status with every run.
Main reported seeds: 213, 313, 413, 613, 713. Example core configs are development
settings and do not automatically execute the full main-table seed matrix.

Reported scores describe historical hosted-model runs. New hosted-model runs
can differ even with identical request parameters. Costs must use actual
request usage and a dated price basis; historical estimates are not invoices.
