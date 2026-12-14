#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eviscale.pipeline import EVISCALE_VERSION, CCEA_VERSION
from eviscale.run_state import canonical_success_rows, is_success_row, read_jsonl


REQUIRED_FILES = {
    "config.resolved.yaml",
    "provenance.json",
    "status.json",
    "report.json",
    "trace.jsonl",
    "attempts.jsonl",
    "failures.jsonl",
    "run_segments.jsonl",
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate and optionally promote an EviScale Core v6 run."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--promote", action="store_true")
    parser.add_argument(
        "--formal-root",
        type=Path,
        default=Path("/work/home/EviScale/artifacts/formal"),
    )
    args = parser.parse_args(argv)

    missing = sorted(
        name for name in REQUIRED_FILES if not (args.run_dir / name).is_file()
    )
    if missing:
        raise SystemExit(f"missing run files: {', '.join(missing)}")

    config = yaml.safe_load(
        (args.run_dir / "config.resolved.yaml").read_text(encoding="utf-8")
    )
    status = json.loads(
        (args.run_dir / "status.json").read_text(encoding="utf-8")
    )
    report = json.loads(
        (args.run_dir / "report.json").read_text(encoding="utf-8")
    )
    provenance = json.loads(
        (args.run_dir / "provenance.json").read_text(encoding="utf-8")
    )
    trace_rows = read_jsonl(args.run_dir / "trace.jsonl")
    canonical = canonical_success_rows(trace_rows)
    success_rows = [row for row in trace_rows if is_success_row(row)]
    final_failures = read_jsonl(args.run_dir / "failures.jsonl")
    segments = read_jsonl(args.run_dir / "run_segments.jsonl")

    failures = []
    if not isinstance(config, dict) or (
        config.get("eviscale_version", config.get("aha_version")) != EVISCALE_VERSION
        or config.get("ccea_version") != CCEA_VERSION
    ):
        failures.append("incompatible_config_version")
    if status.get("status") != "COMPLETE":
        failures.append("run_not_complete")
    if final_failures or int(report.get("skipped_count") or 0):
        failures.append("final_sample_failures")
    if (
        report.get("total") != len(canonical)
        or report.get("completed") != len(canonical)
        or report.get("requested_count") != len(canonical)
    ):
        failures.append("report_trace_count_mismatch")
    if len(success_rows) != len(canonical):
        failures.append("duplicate_successful_sample_ids")
    if report.get("infrastructure_failure_count", 0):
        failures.append("infrastructure_failures_present")
    if not segments:
        failures.append("missing_run_segments")
    if not provenance.get("git_commit") or not provenance.get("git_clean"):
        failures.append("unversioned_or_dirty_source")
    if not all(
        provenance.get(field)
        for field in (
            "skill_builder_id",
            "skill_builder_version",
            "skill_bank_sha256",
        )
    ):
        failures.append("missing_skill_bank_provenance")

    if failures:
        raise SystemExit("validation failed: " + ", ".join(failures))

    if args.promote:
        destination = args.formal_root / args.run_dir.name
        if destination.exists():
            raise SystemExit(f"formal run already exists: {destination}")
        args.formal_root.mkdir(parents=True, exist_ok=True)
        os.replace(args.run_dir, destination)
        for path in destination.rglob("*"):
            if path.is_file():
                path.chmod(0o444)
        destination.chmod(0o555)
        print(destination)
    else:
        print("VALID")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
