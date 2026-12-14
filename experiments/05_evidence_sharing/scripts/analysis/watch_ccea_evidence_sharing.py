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
    condition_diagnostics,
    summarize_condition,
)


DEFAULT_TRACE = Path(
    "/work/home/EviScale/artifacts/staging/"
    "task2_eviscale_core_v6_eval100_704cc11/trace.jsonl"
)
DEFAULT_OUTPUT = Path(
    "/work/home/EviScale/artifacts/analysis/"
    "ccea_evidence_sharing_704cc11"
)


def _percent(value: Any) -> str:
    return "--" if value is None else f"{float(value):.2%}"


def _status(path: Path) -> Mapping[str, Any]:
    if not path.exists():
        return {"status": "NOT_STARTED"}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {"status": "UNKNOWN"}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Print one progress snapshot for the evidence-sharing ablation."
    )
    parser.add_argument("--source-trace", type=Path, default=DEFAULT_TRACE)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    source_rows = _read_jsonl(args.source_trace)
    paths = {
        "Answer-only": args.run_dir / "conditions/answer_only.jsonl",
        "Private Evidence": args.run_dir / "conditions/private_evidence.jsonl",
        "Shared Atomic Evidence": (
            args.run_dir / "conditions/shared_atomic_evidence.jsonl"
        ),
    }
    print(f"Status: {_status(args.run_dir / 'run_status.json').get('status')}")
    for label, path in paths.items():
        raw = _last_by_sample(path) if path.exists() else []
        rows = attach_metrics(raw, source_rows) if raw else []
        summary = summarize_condition(rows)
        name = label.lower().replace(" ", "_").replace("-", "_")
        diagnostics = condition_diagnostics(name, rows)
        print(f"\n[{label}] {len(rows)}/100")
        print(
            f"  Coverage {_percent(summary['coverage'])} "
            f"({summary['coverage_count']}/{len(rows)})"
        )
        print(
            f"  Accuracy {_percent(summary['accuracy'])} "
            f"({summary['correct_count']}/{len(rows)})"
        )
        print(
            f"  Regret   {_percent(summary['selection_regret'])} "
            f"({summary['selection_regret_count']}/{len(rows)})"
        )
        print(
            "  Covered selection "
            f"{_percent(summary['conditional_selection_accuracy'])}"
        )
        if name == "answer_only":
            print(
                "  Majority compliance "
                f"{_percent(diagnostics.get('majority_compliance'))}; "
                f"ties={diagnostics.get('no_majority_count', 0)}"
            )
        elif name == "private_evidence":
            print(
                f"  Evidence resolved={diagnostics.get('evidence_resolved_count', 0)} "
                f"forced={diagnostics.get('forced_choice_count', 0)} "
                f"schema_down={diagnostics.get('schema_downgrade_count', 0)}"
            )
        else:
            print(
                f"  Forced={diagnostics.get('forced_choice_count', 0)}"
            )

    status = _status(args.run_dir / "run_status.json")
    calls = status.get("llm_calls") or {}
    failures = status.get("failures") or {}
    print("\n[Runtime]")
    print(
        f"  logical_calls={calls.get('logical_calls', 0)} "
        f"http_attempts={calls.get('http_attempts', 0)} "
        f"network_retries={calls.get('network_retries', 0)} "
        f"compact_retries={calls.get('compact_retries', 0)}"
    )
    print(
        f"  tokens={calls.get('total_tokens', 0)} "
        f"cost={float(calls.get('reported_cost', 0.0)):.6f} "
        f"failed_samples={len(failures)}"
    )
    if failures:
        print("  failed_ids=" + ", ".join(sorted(failures)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
