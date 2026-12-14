#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parents[1]
CORE_RUNNER = REPOSITORY_ROOT / "scripts" / "runtime" / "run_experiment.py"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run EviScale through the frozen repository core."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-sample", action="append", default=[])
    args = parser.parse_args()

    if not CORE_RUNNER.is_file():
        parser.error(
            "the frozen EviScale core runner is missing; use this package from "
            "inside the complete repository"
        )
    if not args.config.is_file():
        parser.error(f"configuration file does not exist: {args.config}")

    command = [sys.executable, str(CORE_RUNNER), "--config", str(args.config)]
    if args.resume:
        command.append("--resume")
    for sample_id in args.skip_sample:
        command.extend(["--skip-sample", sample_id])
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
