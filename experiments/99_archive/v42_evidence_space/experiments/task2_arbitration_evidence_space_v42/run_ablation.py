from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from pcb_aha.adapters.task2 import load_manifest
from pcb_aha.config import AHAConfig
from pcb_aha.contracts import BundleStatus, ClauseStatus, QueryPolarity
from pcb_aha.pipeline import AHA_VERSION, CCEA_VERSION
from pcb_aha.vlm_client import OpenRouterVLM

from .evidence_views import EvidenceScope
from .metrics import (
    AblationCase,
    CandidateVerdict,
    compare_conditions,
    summarize_cases,
)
from .private_replay import (
    run_private_adjudication,
    sha256_file,
    shared_case_from_trace,
    stable_hypotheses_digest,
    validate_source_trace,
)


EXPERIMENT_ID = "task2_arbitration_evidence_space_v42"
EVIDENCE_SCOPE_VERSION = "private-lane-v1"
LLM_STAT_KEYS = (
    "logical_calls",
    "http_attempts",
    "http_successes",
    "http_failures",
    "network_retries",
    "compact_retries",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "reported_cost",
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not Path(path).exists():
        return []
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"JSONL row must be an object: {path}")
            rows.append(payload)
    return rows


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(dict(payload)), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(_jsonable(dict(row)), ensure_ascii=False) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(_jsonable(dict(row)), ensure_ascii=False) + "\n")


def _stats_delta(before: Mapping[str, Any], after: Mapping[str, Any]) -> Dict[str, Any]:
    delta: Dict[str, Any] = {}
    for key in LLM_STAT_KEYS:
        before_value = before.get(key, 0)
        after_value = after.get(key, 0)
        try:
            value = after_value - before_value
        except TypeError:
            value = 0
        if key == "reported_cost":
            delta[key] = float(value)
        else:
            delta[key] = int(value)
    return delta


def _sum_stats(rows: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    total: Dict[str, Any] = {key: 0 for key in LLM_STAT_KEYS}
    total["reported_cost"] = 0.0
    for row in rows:
        payload = row.get("llm_calls", {})
        if not isinstance(payload, Mapping):
            continue
        for key in LLM_STAT_KEYS:
            try:
                total[key] += float(payload.get(key) or 0.0) if key == "reported_cost" else int(payload.get(key) or 0)
            except (TypeError, ValueError):
                continue
    return total


def _read_llm_ledger(path: Path) -> Dict[str, Any]:
    return _sum_stats(read_jsonl(path))


def _case_payload(case: AblationCase) -> Dict[str, Any]:
    return _jsonable(asdict(case))


def _case_from_payload(payload: Mapping[str, Any]) -> AblationCase:
    verdicts = tuple(
        CandidateVerdict(
            source=str(item.get("source") or ""),
            answer=str(item.get("answer") or ""),
            bundle_status=BundleStatus(str(item.get("bundle_status") or "INVALID")),
            proposition_status=(
                ClauseStatus(str(item["proposition_status"]))
                if item.get("proposition_status") is not None else None
            ),
            e_gate_valid=bool(item.get("e_gate_valid")),
            e_gate_explicit_disproof=bool(
                item.get("e_gate_explicit_disproof")
            ),
        )
        for item in payload.get("candidate_verdicts", [])
        if isinstance(item, Mapping)
    )
    return AblationCase(
        sample_id=str(payload.get("sample_id") or ""),
        gold_answer=str(payload.get("gold_answer") or ""),
        final_answer=payload.get("final_answer"),
        query_mode=QueryPolarity(str(payload.get("query_mode") or "")),
        candidate_answers=tuple(
            (str(item[0]), str(item[1]))
            for item in payload.get("candidate_answers", [])
        ),
        candidate_verdicts=verdicts,
        unresolved=bool(payload.get("unresolved")),
        infrastructure_failure=bool(payload.get("infrastructure_failure")),
    )


def _report(
    cases: Sequence[AblationCase],
    *,
    scope: EvidenceScope,
    model: str,
    token_budgets: Mapping[str, Any],
    source_trace_sha256: str,
    hypotheses_digest: str,
    llm_calls: Mapping[str, Any],
) -> Dict[str, Any]:
    report = summarize_cases(cases).to_dict()
    report.update({
        "aha_version": AHA_VERSION,
        "ccea_version": CCEA_VERSION,
        "evidence_scope": scope.value,
        "model": model,
        "token_budgets": dict(token_budgets),
        "source_trace_sha256": source_trace_sha256,
        "hypotheses_digest": hypotheses_digest,
        "llm_calls": dict(llm_calls),
        "results": [_case_payload(case) for case in cases],
    })
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the v4.2 shared-control/private-evidence ablation."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--trace-in", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", default=AHAConfig().model)
    parser.add_argument("--expected-trace-sha256")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--resume", action="store_true")
    return parser


def _evaluation_samples(samples: Iterable[Any], limit: int) -> List[Any]:
    selected = [
        sample
        for sample in samples
        if sample.split in {"val", "test"}
        and sample.task == "task2"
        and sample.question_type == "choice"
    ]
    return selected[:limit]


def _validate_resume_digest(path: Path, expected_identity: Mapping[str, Any]) -> None:
    if not path.exists():
        raise ValueError("resume identity mismatch: source_trace_digest.json is missing")
    previous = json.loads(path.read_text(encoding="utf-8"))
    mismatches = [
        key for key, value in expected_identity.items()
        if previous.get(key) != value
    ]
    if mismatches:
        raise ValueError(
            "resume identity mismatch for: " + ", ".join(mismatches)
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    if args.limit <= 0:
        raise ValueError("--limit must be positive")

    manifest_samples = load_manifest(args.manifest)
    trace_rows = read_jsonl(args.trace_in)
    trace_sha256 = sha256_file(args.trace_in)
    validate_source_trace(
        trace_rows,
        manifest_samples,
        args.expected_trace_sha256,
        trace_sha256,
        limit=args.limit,
    )
    hypotheses_digest = stable_hypotheses_digest(trace_rows)
    manifest_sha256 = sha256_file(args.manifest)

    evaluation = _evaluation_samples(manifest_samples, args.limit)
    requested_ids = set(args.sample_id)
    available_ids = {sample.sample_id for sample in evaluation}
    unknown_ids = requested_ids - available_ids
    if unknown_ids:
        raise ValueError(
            f"requested sample IDs are outside selected manifest rows: "
            f"{sorted(unknown_ids)}"
        )
    selected_samples = [
        sample for sample in evaluation
        if not requested_ids or sample.sample_id in requested_ids
    ]
    selected_ids = [sample.sample_id for sample in selected_samples]
    config = AHAConfig(model=args.model)
    token_budgets = asdict(config.token_budgets)
    identity = {
        "experiment_id": EXPERIMENT_ID,
        "evidence_scope_version": EVIDENCE_SCOPE_VERSION,
        "aha_version": AHA_VERSION,
        "ccea_version": CCEA_VERSION,
        "model": args.model,
        "token_budgets": token_budgets,
        "source_trace_sha256": trace_sha256,
        "hypotheses_digest": hypotheses_digest,
        "manifest_sha256": manifest_sha256,
        "limit": args.limit,
        "sample_ids": selected_ids,
    }
    source_digest_path = args.out_dir / "source_trace_digest.json"
    if args.resume:
        _validate_resume_digest(source_digest_path, identity)
    _write_json(source_digest_path, {
        **identity,
        "row_count": len(trace_rows),
    })

    trace_by_id = {
        str(row.get("sample_id") or ""): row for row in trace_rows
    }
    shared_cases = [
        shared_case_from_trace(trace_by_id[sample_id])
        for sample_id in selected_ids
    ]

    client = OpenRouterVLM(model=args.model, image_root=args.image_root)
    private_dir = args.out_dir / "private_ablation"
    shared_dir = args.out_dir / "shared_control"
    private_trace_path = private_dir / "trace.jsonl"
    partial_report_path = private_dir / "report.partial.json"
    failures_path = args.out_dir / "failures.jsonl"
    ledger_path = args.out_dir / "llm_call_ledger.jsonl"

    if not args.resume:
        for stale_path in (
            private_dir / "report.json",
            args.out_dir / "comparison.json",
            args.out_dir / "paired_case_table.jsonl",
            args.out_dir / "run_metadata.json",
        ):
            if stale_path.exists():
                stale_path.unlink()
        _write_jsonl(private_trace_path, [])
        _write_jsonl(failures_path, [])
        _write_jsonl(ledger_path, [])
    completed_rows = read_jsonl(private_trace_path)
    completed_by_id: Dict[str, Dict[str, Any]] = {}
    for completed in completed_rows:
        sample_id = str(completed.get("sample_id") or "")
        if sample_id in completed_by_id:
            raise ValueError(f"private trace has duplicate sample ID: {sample_id}")
        if sample_id in selected_ids:
            completed_by_id[sample_id] = completed

    failures_by_id = {
        str(item.get("sample_id") or ""): item
        for item in read_jsonl(failures_path)
        if str(item.get("sample_id") or "") in selected_ids
        and str(item.get("sample_id") or "") not in completed_by_id
    }
    private_cases_by_id = {
        sample_id: _case_from_payload(completed["case"])
        for sample_id, completed in completed_by_id.items()
        if isinstance(completed.get("case"), Mapping)
    }

    def cumulative_llm_calls() -> Dict[str, Any]:
        return _read_llm_ledger(ledger_path)

    shared_report = _report(
        shared_cases,
        scope=EvidenceScope.SHARED,
        model=args.model,
        token_budgets=token_budgets,
        source_trace_sha256=trace_sha256,
        hypotheses_digest=hypotheses_digest,
        llm_calls={"logical_calls": 0, "http_attempts": 0},
    )
    _write_json(shared_dir / "report.json", shared_report)
    initial_partial_cases = [
        private_cases_by_id[sample_id]
        for sample_id in selected_ids
        if sample_id in private_cases_by_id
    ]
    _write_json(partial_report_path, _report(
        initial_partial_cases,
        scope=EvidenceScope.PRIVATE,
        model=args.model,
        token_budgets=token_budgets,
        source_trace_sha256=trace_sha256,
        hypotheses_digest=hypotheses_digest,
        llm_calls=cumulative_llm_calls(),
    ))

    for sample in selected_samples:
        if sample.sample_id in completed_by_id:
            continue
        calls_before = client.call_stats()
        try:
            _decision, private_trace, case = run_private_adjudication(
                client,
                sample,
                trace_by_id[sample.sample_id],
                config,
                trace_sha256,
            )
            private_trace = dict(private_trace)
            private_trace.setdefault("sample_id", sample.sample_id)
            private_trace.setdefault("case", _case_payload(case))
            calls_delta = _stats_delta(calls_before, client.call_stats())
            private_trace["llm_calls"] = calls_delta
            _append_jsonl(private_trace_path, private_trace)
            _append_jsonl(ledger_path, {
                "sample_id": sample.sample_id,
                "outcome": "completed",
                "llm_calls": calls_delta,
            })
            completed_by_id[sample.sample_id] = private_trace
            private_cases_by_id[sample.sample_id] = case
            failures_by_id.pop(sample.sample_id, None)
            partial_cases = [
                private_cases_by_id[sample_id]
                for sample_id in selected_ids
                if sample_id in private_cases_by_id
            ]
            _write_json(partial_report_path, _report(
                partial_cases,
                scope=EvidenceScope.PRIVATE,
                model=args.model,
                token_budgets=token_budgets,
                source_trace_sha256=trace_sha256,
                hypotheses_digest=hypotheses_digest,
                llm_calls=cumulative_llm_calls(),
            ))
        except Exception as exc:
            calls_delta = _stats_delta(calls_before, client.call_stats())
            failure = {
                "sample_id": sample.sample_id,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "llm_calls": calls_delta,
            }
            failures_by_id[sample.sample_id] = failure
            _append_jsonl(ledger_path, {
                "sample_id": sample.sample_id,
                "outcome": "failed",
                "llm_calls": calls_delta,
            })
            _append_jsonl(failures_path, failure)

    _write_jsonl(
        failures_path,
        [
            failures_by_id[sample_id]
            for sample_id in selected_ids
            if sample_id in failures_by_id
        ],
    )
    missing_ids = [
        sample_id for sample_id in selected_ids
        if sample_id not in private_cases_by_id
    ]
    metadata = {
        "aha_version": AHA_VERSION,
        "ccea_version": CCEA_VERSION,
        "evidence_scope": {
            "shared_control": EvidenceScope.SHARED.value,
            "private_ablation": EvidenceScope.PRIVATE.value,
        },
        "model": args.model,
        "token_budgets": token_budgets,
        "source_trace_sha256": trace_sha256,
        "hypotheses_digest": hypotheses_digest,
        "manifest_sha256": manifest_sha256,
        "sample_ids": selected_ids,
        "limit": args.limit,
        "resume": bool(args.resume),
        "llm_calls": cumulative_llm_calls(),
        "completed_sample_ids": [
            sample_id for sample_id in selected_ids
            if sample_id in private_cases_by_id
        ],
        "missing_sample_ids": missing_ids,
        "failure_sample_ids": [
            sample_id for sample_id in selected_ids
            if sample_id in failures_by_id
        ],
    }
    _write_json(args.out_dir / "run_metadata.json", metadata)

    if failures_by_id or missing_ids:
        return 1

    private_cases = [private_cases_by_id[sample_id] for sample_id in selected_ids]
    private_report = _report(
        private_cases,
        scope=EvidenceScope.PRIVATE,
        model=args.model,
        token_budgets=token_budgets,
        source_trace_sha256=trace_sha256,
        hypotheses_digest=hypotheses_digest,
        llm_calls=cumulative_llm_calls(),
    )
    _write_json(private_dir / "report.json", private_report)
    _write_json(partial_report_path, private_report)
    comparison = compare_conditions(shared_cases, private_cases)
    comparison.update({
        "aha_version": AHA_VERSION,
        "ccea_version": CCEA_VERSION,
        "evidence_scope": {
            "shared_control": EvidenceScope.SHARED.value,
            "private_ablation": EvidenceScope.PRIVATE.value,
        },
        "source_trace_sha256": trace_sha256,
        "hypotheses_digest": hypotheses_digest,
    })
    _write_json(args.out_dir / "comparison.json", comparison)
    _write_jsonl(
        args.out_dir / "paired_case_table.jsonl",
        comparison["per_case"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
