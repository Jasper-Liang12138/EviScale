from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Mapping, Sequence

from pcb_aha.contracts import AHAResult, BundleStatus, DecisionStatus


def _rate(correct: int, total: int) -> float:
    return correct / total if total else 0.0


def _status(value: Any) -> str:
    return str(getattr(value, "value", value))


def summarize_results(
    results: Sequence[AHAResult], *, adapter: Any | None = None
) -> Dict[str, Any]:
    total = len(results)
    source_names = sorted(
        {source for result in results for source in result.hypotheses}
    )
    source_metrics: Dict[str, Any] = {}
    for source in source_names:
        active = 0
        correct = 0
        for result in results:
            hypothesis = result.hypotheses.get(source)
            if hypothesis is None or hypothesis.locked_answer is None:
                continue
            active += 1
            if (
                result.gold_answer is not None
                and hypothesis.locked_answer.answer_id == result.gold_answer.answer_id
            ):
                correct += 1
        source_metrics[source] = {
            "active_count": active,
            "correct_count": correct,
            "accuracy": _rate(correct, active),
            "coverage": _rate(active, total),
        }

    candidate_oracle_correct = sum(
        result.gold_answer is not None
        and any(
            hypothesis.locked_answer is not None
            and hypothesis.locked_answer.answer_id == result.gold_answer.answer_id
            for hypothesis in result.hypotheses.values()
        )
        for result in results
    )
    ccea_correct = sum(
        result.gold_answer is not None
        and result.decision.final_answer == result.gold_answer.answer_id
        for result in results
    )
    evidence_results = [
        result
        for result in results
        if result.decision.status is DecisionStatus.RESOLVED_BY_EVIDENCE
    ]
    evidence_correct = sum(
        result.gold_answer is not None
        and result.decision.final_answer == result.gold_answer.answer_id
        for result in evidence_results
    )
    forced_count = sum(result.decision.forced_choice_used for result in results)
    decision_distribution = Counter(
        result.decision.status.value for result in results
    )
    bundle_distribution: Counter[str] = Counter()
    infrastructure_failures = 0
    for result in results:
        bundles = result.adjudication.get("bundles", {})
        for bundle in bundles.values():
            raw_status = bundle.status if hasattr(bundle, "status") else bundle.get("status")
            bundle_distribution[_status(raw_status)] += 1
        diagnostics = result.adjudication.get("diagnostics", {})
        infrastructure_failures += int(bool(diagnostics.get("infrastructure_failure")))

    report: Dict[str, Any] = {
        "total": total,
        "completed": sum(result.decision.final_answer is not None for result in results),
        "source_hypothesis_metrics": source_metrics,
        "candidate_oracle_correct": candidate_oracle_correct,
        "candidate_oracle_accuracy": _rate(candidate_oracle_correct, total),
        "ccea_correct": ccea_correct,
        "ccea_accuracy": _rate(ccea_correct, total),
        "strict_answer_accuracy": _rate(ccea_correct, total),
        "ccea_oracle_gap": candidate_oracle_correct - ccea_correct,
        "ccea_oracle_gap_cases": [
            result.sample_id
            for result in results
            if result.gold_answer is not None
            and any(
                hypothesis.locked_answer is not None
                and hypothesis.locked_answer.answer_id == result.gold_answer.answer_id
                for hypothesis in result.hypotheses.values()
            )
            and result.decision.final_answer != result.gold_answer.answer_id
        ],
        "evidence_resolved_count": len(evidence_results),
        "evidence_resolved_accuracy": _rate(evidence_correct, len(evidence_results)),
        "forced_choice_count": forced_count,
        "forced_choice_rate": _rate(forced_count, total),
        "decision_status_distribution": dict(decision_distribution),
        "bundle_status_distribution": dict(bundle_distribution),
        "infrastructure_failure_count": infrastructure_failures,
    }
    report_hook = getattr(adapter, "report_metrics", None)
    if callable(report_hook):
        report["task_metrics"] = dict(report_hook(results))
    return report
