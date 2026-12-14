# Contributing

Read `AGENTS.md` and `docs/ARCHITECTURE.md` before changing pipeline contracts.
Use Python 3.10 or newer and install `pip install -e '.[task2,dev]'`.
Run `python -m pytest -q` and `python scripts/release/check_public_release.py`.
Describe behavior changes and relevant validation in pull requests.
Keep generic logic in `eviscale/`, task rules in adapters, and experiment
controls under `experiments/`. Never commit datasets, credentials, traces,
Skill Banks or generated results. Use synthetic fixtures in tests.
