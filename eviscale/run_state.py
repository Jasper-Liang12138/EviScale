from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from eviscale.contracts import EviScaleResult


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return []
    rows = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def is_success_row(payload: Mapping[str, Any]) -> bool:
    return (
        not payload.get("skipped")
        and isinstance(payload.get("decision"), Mapping)
        and isinstance(payload.get("hypotheses"), Mapping)
        and bool(payload.get("sample_id"))
    )


def canonical_success_rows(
    rows: Iterable[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    canonical: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not is_success_row(row):
            continue
        canonical[str(row["sample_id"])] = dict(row)
    return canonical


def canonical_results(path: str | Path) -> list[EviScaleResult]:
    rows = canonical_success_rows(read_jsonl(path))
    return [EviScaleResult.from_dict(rows[sample_id]) for sample_id in sorted(rows)]


def final_failure_rows(
    requested_sample_ids: Iterable[str],
    success_rows: Mapping[str, Mapping[str, Any]],
    attempts: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    latest_failures: dict[str, dict[str, Any]] = {}
    for row in attempts:
        if row.get("outcome") != "FAILED":
            continue
        sample_id = str(row.get("sample_id") or "")
        if sample_id:
            latest_failures[sample_id] = dict(row)
    return [
        latest_failures.get(sample_id, {
            "sample_id": sample_id,
            "outcome": "FAILED",
            "error_type": "MissingResult",
            "error": "sample has no successful canonical result",
        })
        for sample_id in requested_sample_ids
        if sample_id not in success_rows
    ]
