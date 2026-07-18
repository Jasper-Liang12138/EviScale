#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


REQUIRED_FILES = {
    "config.resolved.yaml",
    "provenance.json",
    "status.json",
    "report.json",
    "trace.jsonl",
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Validate and optionally promote a PCB-AHA staging run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--promote", action="store_true")
    parser.add_argument("--formal-root", type=Path, default=Path("/work/home/PCB_AHA/artifacts/formal"))
    args = parser.parse_args(argv)
    missing = sorted(name for name in REQUIRED_FILES if not (args.run_dir / name).is_file())
    if missing:
        raise SystemExit(f"missing run files: {', '.join(missing)}")
    status = json.loads((args.run_dir / "status.json").read_text(encoding="utf-8"))
    report = json.loads((args.run_dir / "report.json").read_text(encoding="utf-8"))
    provenance = json.loads((args.run_dir / "provenance.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (args.run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    sample_ids = [str(row.get("sample_id") or "") for row in rows]
    failures = []
    if status.get("status") != "COMPLETE":
        failures.append("run_not_complete")
    if report.get("total") != len(rows) or report.get("completed") != len(rows):
        failures.append("report_trace_count_mismatch")
    if len(sample_ids) != len(set(sample_ids)):
        failures.append("duplicate_sample_ids")
    if report.get("infrastructure_failure_count", 0):
        failures.append("infrastructure_failures_present")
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
