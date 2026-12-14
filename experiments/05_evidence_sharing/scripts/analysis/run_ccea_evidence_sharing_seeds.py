#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


DEFAULT_SEEDS = (13, 37, 71, 101, 131)
DEFAULT_OUTPUT = Path(
    "/work/home/EviScale/artifacts/analysis/"
    "ccea_evidence_sharing_seed5_704cc11_v1"
)
RUNNER = Path(__file__).with_name("run_ccea_evidence_sharing.py")
DEFAULT_TRACE = Path(
    "/work/home/EviScale/artifacts/staging/"
    "task2_eviscale_core_v6_eval100_704cc11/trace.jsonl"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run five seed repeats of the evidence-sharing ablation."
    )
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--trace-in", type=Path, default=DEFAULT_TRACE)
    parser.add_argument("--expected-trace-sha256", default="")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
    )
    parser.add_argument("--sample-id", action="append", default=[])
    args = parser.parse_args(argv)

    if len(args.seeds) != len(set(args.seeds)):
        parser.error("seeds must be unique")
    trace_sha256 = _sha256(args.trace_in)
    if (
        args.expected_trace_sha256
        and trace_sha256 != args.expected_trace_sha256
    ):
        parser.error("source trace SHA256 does not match")
    args.out_root.mkdir(parents=True, exist_ok=True)
    status_path = args.out_root / "seed_run_status.json"
    seed_states: dict[str, dict[str, Any]] = {}

    for index, seed in enumerate(args.seeds, 1):
        seed_dir = args.out_root / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        seed_states[str(seed)] = {
            "status": "RUNNING",
            "return_code": None,
        }
        _write_json(status_path, {
            "status": "RUNNING",
            "seeds": list(args.seeds),
            "current_seed": seed,
            "completed_seed_count": sum(
                item.get("status") == "COMPLETE"
                for item in seed_states.values()
            ),
            "parallel_conditions": True,
            "seed_states": seed_states,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        command = [
            sys.executable,
            str(RUNNER),
            "--out-dir",
            str(seed_dir),
            "--seed",
            str(seed),
            "--trace-in",
            str(args.trace_in),
            "--expected-trace-sha256",
            trace_sha256,
        ]
        for sample_id in args.sample_id:
            command.extend(("--sample-id", sample_id))
        print(
            f"[seed {index}/{len(args.seeds)}] {seed}",
            flush=True,
        )
        with (seed_dir / "run.log").open("a", encoding="utf-8") as log:
            result = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        seed_states[str(seed)] = {
            "status": "COMPLETE" if result.returncode == 0 else "FAILED",
            "return_code": result.returncode,
        }

    failed = [
        seed for seed, state in seed_states.items()
        if state["status"] != "COMPLETE"
    ]
    final_status = "COMPLETE" if not failed else "COMPLETE_WITH_FAILURES"
    _write_json(status_path, {
        "status": final_status,
        "seeds": list(args.seeds),
        "current_seed": None,
        "completed_seed_count": sum(
            item.get("status") == "COMPLETE"
            for item in seed_states.values()
        ),
        "parallel_conditions": True,
        "seed_states": seed_states,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    })
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
