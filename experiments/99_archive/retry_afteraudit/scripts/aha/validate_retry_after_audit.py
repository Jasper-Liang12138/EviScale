#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable


ORIGINAL_INVALID_SUFFIXES = {
    "en-18", "en-20", "en-85", "en-87", "en-108",
    "en-135", "en-144", "en-145", "en-153", "en-177",
}


def _matches_suffix(sample_id: str, suffix: str) -> bool:
    return sample_id == suffix or sample_id.endswith(f"-{suffix}")


def _bundle_statuses(result: Dict[str, Any]) -> Iterable[str]:
    bundles = result.get("adjudication", {}).get("bundles", {})
    for bundle in bundles.values():
        yield str(bundle.get("status") or "")


def validate_pilot(report: Dict[str, Any]) -> Dict[str, Any]:
    results = report.get("results", [])
    invalid_rows = [
        row for row in results
        if any(_matches_suffix(str(row.get("sample_id") or ""), suffix) for suffix in ORIGINAL_INVALID_SUFFIXES)
    ]
    recovered = sum(
        len(row.get("adjudication", {}).get("audit_rounds", [])) > 1
        and any(status in {"FULL", "PARTIAL"} for status in _bundle_statuses(row))
        for row in invalid_rows
    )
    correct = sum(
        str(row.get("decision", {}).get("final_answer") or "")
        == str(row.get("gold_answer") or "")
        for row in invalid_rows
    )
    checks = {
        "total_is_21": int(report.get("total") or 0) == 21,
        "non_empty_is_21": int(report.get("non_empty_final_answer_count") or 0) == 21,
        "infrastructure_failure_zero": int(report.get("infrastructure_failure_count") or 0) == 0,
        "masked_recurrence_zero": int(report.get("masked_answer_recurrence_count") or 0) == 0,
        "original_invalid_rows_is_10": len(invalid_rows) == 10,
        "original_invalid_recovered_at_least_5": recovered >= 5,
        "original_invalid_correct_at_least_3": correct >= 3,
    }
    return {
        "mode": "pilot21",
        "passed": all(checks.values()),
        "checks": checks,
        "original_invalid_recovered": recovered,
        "original_invalid_correct": correct,
    }


def validate_eval(report: Dict[str, Any], source: Dict[str, Any]) -> Dict[str, Any]:
    strict = float(report.get("strict_answer_accuracy") or 0.0)
    source_strict = float(source.get("strict_answer_accuracy") or 0.0)
    oracle = float(report.get("candidate_oracle_accuracy") or 0.0)
    source_oracle = float(source.get("candidate_oracle_accuracy") or 0.0)
    checks = {
        "total_is_100": int(report.get("total") or 0) == 100,
        "non_empty_is_100": int(report.get("non_empty_final_answer_count") or 0) == 100,
        "infrastructure_failure_zero": int(report.get("infrastructure_failure_count") or 0) == 0,
        "masked_recurrence_zero": int(report.get("masked_answer_recurrence_count") or 0) == 0,
        "strict_non_regression": strict >= source_strict,
        "candidate_oracle_gain_at_least_002": oracle >= source_oracle + 0.02 - 1e-12,
    }
    return {
        "mode": "eval100",
        "passed": all(checks.values()),
        "checks": checks,
        "strict_answer_accuracy": strict,
        "source_strict_answer_accuracy": source_strict,
        "candidate_oracle_accuracy": oracle,
        "source_candidate_oracle_accuracy": source_oracle,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot21", "eval100"), required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--source-report", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    if args.mode == "pilot21":
        validation = validate_pilot(report)
    else:
        if args.source_report is None:
            parser.error("--source-report is required for eval100")
        validation = validate_eval(report, json.loads(args.source_report.read_text()))
    rendered = json.dumps(validation, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(rendered)
    print(rendered, end="")
    return 0 if validation["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
