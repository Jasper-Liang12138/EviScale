#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import yaml


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = EXPERIMENT_ROOT.parents[1]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from validate_matrix import DEFAULT_MATRIX, MatrixJob, load_and_validate


JOB_RUNNER = EXPERIMENT_ROOT / "scripts" / "runtime" / "run_mixed_all_evidence.py"


def _validate_job_config(path: Path, job: MatrixJob) -> None:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"job config must be a YAML mapping: {path.name}")
    expected = {
        "model": job.model,
        "provider": job.provider,
        "base_seed": job.seed,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"{path.name}: {key} does not match matrix")
    sampling = payload.get("sampling")
    if not isinstance(sampling, dict) or sampling.get("seed") != job.seed:
        raise ValueError(f"{path.name}: sampling seed does not match matrix")


def resolve_job_configs(jobs: Sequence[MatrixJob], config_dir: Path) -> list[Path]:
    expected = {
        f"{job.model_key}-seed{job.seed}.yaml": job
        for job in jobs
    }
    actual = {path.name: path for path in config_dir.glob("*.yaml")}
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing:
        raise ValueError("missing job configs: " + ", ".join(missing))
    if extra:
        raise ValueError("unexpected job configs: " + ", ".join(extra))
    ordered: list[Path] = []
    for name, job in expected.items():
        path = actual[name]
        _validate_job_config(path, job)
        ordered.append(path)
    return ordered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the frozen 4 x 5 Mixed/All-Evidence matrix.")
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    try:
        jobs = load_and_validate(args.matrix)
        configs = resolve_job_configs(jobs, args.config_dir)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))

    for index, config in enumerate(configs, 1):
        print(f"[matrix] {index}/{len(configs)} {config.name}", flush=True)
        command = [sys.executable, str(JOB_RUNNER), "--config", str(config)]
        if args.resume:
            command.append("--resume")
        completed = subprocess.run(command, cwd=REPOSITORY_ROOT, check=False)
        if completed.returncode != 0:
            return completed.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
