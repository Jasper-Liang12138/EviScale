#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_SOURCE_RUN = Path(
    "/work/home/EviScale/artifacts/staging/"
    "task2_eviscale_core_v6_eval100_shg_seed113_137_171"
)
DEFAULT_OUTPUT = Path(
    "/work/home/EviScale/artifacts/analysis/"
    "ccea_evidence_sharing_shg_seed113_137_171_seed5_704cc11_v1"
)
SEED_RUNNER = Path(__file__).with_name(
    "run_ccea_evidence_sharing_seeds.py"
)
SEED_REPORTER = Path(__file__).with_name(
    "report_ccea_evidence_sharing_seeds.py"
)


def _write_status(path: Path, status: str, **extra: Any) -> None:
    payload = {
        "status": status,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        **extra,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _source_status(path: Path) -> str:
    if not path.exists():
        return "NOT_STARTED"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "UPDATING"
    return str(payload.get("status") or "UNKNOWN")


def _canonical_success_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_count: int,
) -> list[dict[str, Any]]:
    order: list[str] = []
    canonical: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = str(row.get("sample_id") or "")
        if not sample_id:
            raise ValueError("source trace contains an empty sample_id")
        if sample_id not in order:
            order.append(sample_id)
        if row.get("skipped"):
            continue
        if not isinstance(row.get("decision"), Mapping):
            continue
        if not isinstance(row.get("hypotheses"), Mapping):
            continue
        canonical[sample_id] = dict(row)
    if len(canonical) != expected_count:
        raise ValueError(
            "source trace must contain "
            f"{expected_count} successful rows, got {len(canonical)}"
        )
    return [canonical[sample_id] for sample_id in order]


def _read_trace(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError("source trace row must be a JSON object")
        rows.append(payload)
    return _canonical_success_rows(rows, expected_count=100)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, default=str) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Wait for a new SHG-seed Eval100 trace, then run five-seed "
            "evidence-sharing repeats and aggregate the results."
        )
    )
    parser.add_argument(
        "--source-run-dir", type=Path, default=DEFAULT_SOURCE_RUN
    )
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--poll-seconds", type=float, default=20.0)
    args = parser.parse_args(argv)
    if args.poll_seconds <= 0:
        parser.error("poll-seconds must be positive")

    args.out_root.mkdir(parents=True, exist_ok=True)
    chain_status = args.out_root / "chain_status.json"
    source_status_path = args.source_run_dir / "status.json"
    source_trace = args.source_run_dir / "trace.jsonl"

    try:
        while True:
            status = _source_status(source_status_path)
            _write_status(
                chain_status,
                "WAITING_FOR_SHG",
                source_status=status,
                source_run_dir=str(args.source_run_dir),
            )
            if status == "COMPLETE":
                break
            if status == "COMPLETE_WITH_SKIPS":
                _write_status(
                    chain_status,
                    "WAITING_FOR_SOURCE_RECOVERY",
                    source_status=status,
                    source_run_dir=str(args.source_run_dir),
                )
                time.sleep(args.poll_seconds)
                continue
            if status == "FAILED":
                raise RuntimeError("source SHG run failed")
            time.sleep(args.poll_seconds)

        rows = _read_trace(source_trace)
        frozen_trace = args.out_root / "frozen_source_trace.jsonl"
        _write_jsonl(frozen_trace, rows)
        trace_sha256 = _sha256(frozen_trace)
        _write_status(
            chain_status,
            "RUNNING_FIVE_SEEDS",
            source_status="COMPLETE",
            source_trace=str(frozen_trace),
            source_trace_raw=str(source_trace),
            source_trace_sha256=trace_sha256,
            sample_count=len(rows),
        )
        subprocess.run(
            [
                sys.executable,
                str(SEED_RUNNER),
                "--trace-in",
                str(frozen_trace),
                "--expected-trace-sha256",
                trace_sha256,
                "--out-root",
                str(args.out_root),
            ],
            check=True,
        )
        _write_status(
            chain_status,
            "REPORTING",
            source_trace=str(frozen_trace),
            source_trace_sha256=trace_sha256,
            sample_count=len(rows),
        )
        subprocess.run(
            [
                sys.executable,
                str(SEED_REPORTER),
                "--source-trace",
                str(frozen_trace),
                "--run-root",
                str(args.out_root),
            ],
            check=True,
        )
        _write_status(
            chain_status,
            "COMPLETE",
            source_trace=str(frozen_trace),
            source_trace_raw=str(source_trace),
            source_trace_sha256=trace_sha256,
            sample_count=len(rows),
        )
        return 0
    except Exception as error:
        _write_status(
            chain_status,
            "FAILED",
            source_status=_source_status(source_status_path),
            error=f"{type(error).__name__}: {error}",
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
