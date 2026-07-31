#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


REGRESSION_IDS = (
    "en-19", "en-70", "en-103", "en-147", "en-160",
    "en-175", "en-212", "en-224", "en-238", "en-248",
)
RESCUE_IDS = ("en-71", "en-162")


def rows(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hypothesis_digest(values: Iterable[Dict[str, Any]]) -> str:
    payload = [
        {"sample_id": row.get("sample_id"), "hypotheses": row.get("hypotheses")}
        for row in values
    ]
    encoded = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def short_id(sample_id: str) -> str:
    return sample_id.rsplit("-", 2)[-2] + "-" + sample_id.rsplit("-", 1)[-1]


def first_hypotheses(row: Dict[str, Any]) -> Dict[str, Any]:
    rounds = row.get("adjudication", {}).get("audit_rounds", [])
    if rounds and isinstance(rounds[0], dict):
        hypotheses = rounds[0].get("hypotheses")
        if isinstance(hypotheses, dict) and hypotheses:
            return hypotheses
    return row.get("hypotheses", {})


def first_round_has_gold(row: Dict[str, Any]) -> bool:
    gold = str(row.get("gold_answer") or "").upper()
    return any(
        str(card.get("locked_answer") or card.get("answer") or "").upper() == gold
        for card in first_hypotheses(row).values() if isinstance(card, dict)
    )


def no_audit_loop(row: Dict[str, Any]) -> bool:
    audit = row.get("adjudication", {}).get("audit_loop", {})
    return not bool(audit.get("loop_triggered"))


def final_is_correct(row: Dict[str, Any]) -> bool:
    return str(row.get("decision", {}).get("final_answer") or "").upper() == str(
        row.get("gold_answer") or ""
    ).upper()


def parse_source(value: str) -> Tuple[str, Path]:
    run, separator, path = value.partition("=")
    if not separator or not run or not path:
        raise ValueError("--source-trace must use RUN=PATH")
    return run, Path(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-trace", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sources = dict(parse_source(value) for value in args.source_trace)
    source_rows = {run: rows(path) for run, path in sources.items()}
    indexed = {
        short_id(str(row.get("sample_id") or "")): (run, row)
        for run, values in source_rows.items() for row in values
    }
    missing = sorted(set(REGRESSION_IDS + RESCUE_IDS) - set(indexed))
    if missing:
        raise ValueError(f"required pilot cases missing: {missing}")

    excluded = set(REGRESSION_IDS + RESCUE_IDS)
    control_groups: Dict[str, deque[Tuple[str, Dict[str, Any]]]] = defaultdict(deque)
    for run, values in source_rows.items():
        for row in values:
            if short_id(str(row.get("sample_id") or "")) in excluded:
                continue
            if not (no_audit_loop(row) and final_is_correct(row) and first_round_has_gold(row)):
                continue
            intent = str(row.get("admission", {}).get("question_intent") or "unknown")
            control_groups[intent].append((run, row))
    controls: List[Tuple[str, Dict[str, Any]]] = []
    while len(controls) < 8 and any(control_groups.values()):
        for intent in sorted(control_groups):
            if control_groups[intent] and len(controls) < 8:
                controls.append(control_groups[intent].popleft())
    if len(controls) != 8:
        raise ValueError(f"expected 8 eligible controls, found {len(controls)}")

    cases = []
    for role, ids in (("audit_regression", REGRESSION_IDS), ("audit_rescue", RESCUE_IDS)):
        for sample_short_id in ids:
            run, row = indexed[sample_short_id]
            cases.append({
                "occurrence_id": sample_short_id,
                "sample_id": row["sample_id"],
                "source_run": run,
                "role": role,
                "coverage_tags": [sample_short_id, role],
            })
    for run, row in controls:
        sample_short_id = short_id(str(row["sample_id"]))
        intent = str(row.get("admission", {}).get("question_intent") or "unknown")
        cases.append({
            "occurrence_id": sample_short_id,
            "sample_id": row["sample_id"],
            "source_run": run,
            "role": "control",
            "coverage_tags": ["control", intent],
        })

    payload = {
        "pilot_id": "ccea-direct-observation-vlm-edge-v6-pilot20",
        "source_trace_sha256": {
            run: sha256(path) for run, path in sources.items()
        },
        "source_hypotheses_digests": {
            run: hypothesis_digest(source_rows[run]) for run in sources
        },
        "cases": cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
