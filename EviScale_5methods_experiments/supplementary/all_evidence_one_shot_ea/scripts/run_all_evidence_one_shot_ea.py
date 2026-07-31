#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

from frozen_transport import FrozenTransport
from validate_configs import EXPECTED, validate


SUPPLEMENT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_DIR = SUPPLEMENT_ROOT / "configs" / "seeds"
CORE_RUNNER = Path("scripts") / "aha" / "run_all_evidence_oneshot.py"


def _all_seed_configs(config_dir: Path) -> list[Path]:
    expected_names = [f"seed{seed}.yaml" for seed in EXPECTED]
    actual_names = sorted(path.name for path in config_dir.glob("seed*.yaml"))
    if actual_names != sorted(expected_names):
        raise ValueError(
            "config directory must contain exactly: " + ", ".join(expected_names)
        )
    return [config_dir / name for name in expected_names]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the five-seed All-Evidence One-Shot with EA supplement."
    )
    parser.add_argument(
        "--core-repo",
        type=Path,
        required=True,
        help="Core checkout containing scripts/aha/run_all_evidence_oneshot.py.",
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--config", type=Path, help="Run one seed YAML file.")
    selection.add_argument(
        "--all-seeds",
        action="store_true",
        help="Run exactly seeds 213, 313, 413, 613, and 713 in order.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=DEFAULT_CONFIG_DIR,
        help="Directory containing the five seed YAML files.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--transport-audit",
        type=Path,
        help="Optional JSONL log containing only routing, usage, and response metadata.",
    )
    args = parser.parse_args(argv)

    core_runner = args.core_repo.resolve() / CORE_RUNNER
    if not core_runner.is_file():
        parser.error(f"core runner not found: {core_runner}")

    if args.all_seeds:
        try:
            configs = _all_seed_configs(args.config_dir.resolve())
        except ValueError as error:
            parser.error(str(error))
    else:
        config = args.config.resolve()
        if not config.is_file():
            parser.error(f"config not found: {config}")
        configs = [config]

    for config in configs:
        payload = yaml.safe_load(config.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("base_seed") not in EXPECTED:
            parser.error(f"unsupported seed config: {config}")
        validate(config, int(payload["base_seed"]))

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        parser.error("OPENROUTER_API_KEY is not configured")
    audit_path = args.transport_audit.resolve() if args.transport_audit else None
    with FrozenTransport(api_key=api_key, audit_path=audit_path) as transport:
        child_environment = os.environ.copy()
        child_environment["OPENROUTER_BASE_URL"] = transport.base_url
        child_environment["OPENROUTER_API_KEY"] = "local-transport-credential"
        for config in configs:
            command = [sys.executable, str(core_runner), "--config", str(config)]
            if args.resume:
                command.append("--resume")
            print(f"Running {config.name}", flush=True)
            completed = subprocess.run(
                command,
                cwd=args.core_repo.resolve(),
                env=child_environment,
                check=False,
            )
            if completed.returncode != 0:
                return completed.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
