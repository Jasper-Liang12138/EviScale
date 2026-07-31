#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

DELIVERY_ROOT = Path(__file__).resolve().parents[2]
CORE_ROOT = Path(
    os.environ.get("AHA_CORE_ROOT", Path(__file__).resolve().parents[4])
).resolve()
SCRIPT_ROOT = Path(__file__).resolve().parent
for path in (CORE_ROOT, SCRIPT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from model_matrix import MODEL_EXPERIMENTS, ModelExperiment, process_environment


def _validate_config(config_path: Path, experiment: ModelExperiment) -> None:
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if payload.get("model") != experiment.model:
        raise ValueError(f"{config_path}: unexpected model")
    if payload.get("run_id") != experiment.run_id:
        raise ValueError(f"{config_path}: unexpected run_id")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the AHA Core v6 Eval100 model matrix.")
    parser.add_argument("--proxy-url", help="HTTP proxy used only by GPT-5-nano and Gemini")
    parser.add_argument("--max-parallel", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-directory", type=Path, default=Path("/tmp/aha_core_v6_model_matrix_v1"))
    args = parser.parse_args(argv)
    if args.max_parallel < 1:
        parser.error("--max-parallel must be positive")

    config_root = DELIVERY_ROOT / "configs" / "formal"
    jobs = []
    for experiment in MODEL_EXPERIMENTS:
        config_path = config_root / experiment.config_name
        _validate_config(config_path, experiment)
        command = [
            sys.executable,
            str(CORE_ROOT / "scripts" / "aha" / "run_experiment.py"),
            "--config",
            str(config_path),
        ]
        if args.resume:
            command.append("--resume")
        environment = process_environment(experiment, proxy_url=args.proxy_url)
        jobs.append((experiment, command, environment))

    if args.dry_run:
        print(json.dumps([
            {
                "key": experiment.key,
                "model": experiment.model,
                "run_id": experiment.run_id,
                "proxy": experiment.proxy_required,
                "command": command,
            }
            for experiment, command, _ in jobs
        ], indent=2))
        return 0

    args.log_directory.mkdir(parents=True, exist_ok=True)

    def run(job):
        experiment, command, environment = job
        log_path = args.log_directory / f"{experiment.key}.log"
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(f"START {experiment.model}\n")
            stream.flush()
            completed = subprocess.run(
                command,
                cwd=CORE_ROOT,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
            stream.write(f"EXIT {completed.returncode}\n")
        return experiment.key, completed.returncode, str(log_path)

    exit_code = 0
    with ThreadPoolExecutor(max_workers=min(args.max_parallel, len(jobs))) as executor:
        futures = {executor.submit(run, job): job[0] for job in jobs}
        for future in as_completed(futures):
            key, return_code, log_path = future.result()
            print(json.dumps({"key": key, "return_code": return_code, "log": log_path}), flush=True)
            exit_code = max(exit_code, int(return_code != 0))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
