#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from report_ccea_evidence_sharing import (
    _last_by_sample,
    _read_jsonl,
    attach_metrics,
    summarize_condition,
)
from run_ccea_evidence_sharing_seeds import DEFAULT_OUTPUT, DEFAULT_SEEDS


DEFAULT_TRACE = Path(
    "/work/home/EviScale/artifacts/staging/"
    "task2_eviscale_core_v6_eval100_704cc11/trace.jsonl"
)
CONDITIONS = (
    ("AO", "answer_only"),
    ("Private", "private_evidence"),
    ("Shared", "shared_atomic_evidence"),
)


def _status(path: Path) -> Mapping[str, Any]:
    if not path.exists():
        return {"status": "NOT_STARTED"}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"status": "UPDATING"}
    return payload if isinstance(payload, dict) else {"status": "UNKNOWN"}


def _metric(path: Path, source_rows: Sequence[Mapping[str, Any]]) -> str:
    if not path.exists():
        return "0/100 acc=--"
    rows = attach_metrics(_last_by_sample(path), source_rows)
    summary = summarize_condition(rows)
    accuracy = summary.get("accuracy")
    regret = summary.get("selection_regret")
    return (
        f"{len(rows)}/100 acc={accuracy:.2%} regret={regret:.2%}"
        if accuracy is not None and regret is not None
        else f"{len(rows)}/100 acc=--"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Print one progress snapshot for five seed repeats."
    )
    parser.add_argument("--source-trace", type=Path, default=DEFAULT_TRACE)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS)
    )
    args = parser.parse_args(argv)

    source_rows = _read_jsonl(args.source_trace)
    overall = _status(args.run_root / "seed_run_status.json")
    print(
        f"Overall: {overall.get('status')} "
        f"completed={overall.get('completed_seed_count', 0)}/{len(args.seeds)}"
    )
    for seed in args.seeds:
        seed_dir = args.run_root / f"seed_{seed}"
        status = _status(seed_dir / "run_status.json")
        print(f"\n[seed={seed}] {status.get('status')}")
        for label, condition in CONDITIONS:
            path = seed_dir / "conditions" / f"{condition}.jsonl"
            print(f"  {label:<7} {_metric(path, source_rows)}")
        calls = status.get("llm_calls") or {}
        failures = status.get("failures") or {}
        print(
            f"  calls={calls.get('logical_calls', 0)} "
            f"retries={calls.get('network_retries', 0)}+"
            f"{calls.get('compact_retries', 0)} "
            f"cost={float(calls.get('reported_cost', 0.0)):.6f} "
            f"failures={len(failures)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
