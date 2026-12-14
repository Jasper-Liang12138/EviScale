from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Mapping, Sequence

from eviscale.contracts import EviScaleResult, BundleStatus, DecisionStatus


def _rate(correct: int, total: int) -> float:
    return correct / total if total else 0.0


def _status(value: Any) -> str:
    return str(getattr(value, "value", value))


def summarize_results(
    results: Sequence[EviScaleResult], *, adapter: Any | None = None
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
            "all_sample_accuracy": _rate(correct, total),
            "coverage": _rate(active, total),
        }

    candidate_disagreement_count = 0
    candidate_complementarity_count = 0
    for result in results:
        answers = {
            hypothesis.locked_answer.answer_id
            for hypothesis in result.hypotheses.values()
            if hypothesis.locked_answer is not None
        }
        disagrees = len(answers) > 1
        candidate_disagreement_count += int(disagrees)
        gold = result.gold_answer.answer_id if result.gold_answer is not None else None
        candidate_complementarity_count += int(
            disagrees and gold in answers and any(answer != gold for answer in answers)
        )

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
    polarity_distribution: Counter[str] = Counter()
    infrastructure_failures = 0
    parser_fallback_count = 0
    parsed_option_count = 0
    audit_retry_count = 0
    audit_recovery_count = 0
    clause_truth_distribution: Counter[str] = Counter()
    clause_nei_reason_distribution: Counter[str] = Counter()
    clause_evidence_reference_count = 0
    clause_opposing_reference_count = 0
    clause_rejected_evidence_count = 0
    clause_schema_downgrade_count = 0
    fusion_proposal_count = 0
    fusion_evidence_count = 0
    fusion_group_count = 0
    fusion_merged_proposal_count = 0
    fusion_group_size_distribution: Counter[str] = Counter()
    fusion_cross_source_group_count = 0
    fusion_fallback_count = 0
    fusion_vlm_skipped_count = 0
    ea_parallel_seconds = 0.0
    ea_sequential_estimate_seconds = 0.0
    shg_parallel_seconds = 0.0
    shg_sequential_estimate_seconds = 0.0
    grounded_evidence_count = 0
    grounded_evidence_rejected_count = 0
    candidate_image_violation_count = 0
    for result in results:
        admission_parallel = (
            result.admission.get("diagnostics", {}).get("parallel_execution", {})
        )
        ea_parallel_seconds += float(admission_parallel.get("elapsed_seconds") or 0.0)
        ea_sequential_estimate_seconds += float(
            admission_parallel.get("sequential_estimate_seconds")
            or admission_parallel.get("elapsed_seconds")
            or 0.0
        )
        shg_parallel = result.admission.get("shg_parallel", {})
        shg_parallel_seconds += float(
            shg_parallel.get("single_call_wave", {}).get("elapsed_seconds") or 0.0
        )
        for hypothesis in result.hypotheses.values():
            bundle = hypothesis.evidence_bundle
            if bundle is None:
                continue
            grounded_evidence_count += len(bundle.evidence)
            grounded_evidence_rejected_count += len(
                bundle.diagnostics.get("rejected", [])
            )
            shg_sequential_estimate_seconds += float(
                hypothesis.provenance.get("source_grounded_elapsed_seconds") or 0.0
            )
        bundles = result.adjudication.get("bundles", {})
        for bundle in bundles.values():
            raw_status = bundle.status if hasattr(bundle, "status") else bundle.get("status")
            bundle_distribution[_status(raw_status)] += 1
        diagnostics = result.adjudication.get("diagnostics", {})
        infrastructure_failures += int(bool(diagnostics.get("infrastructure_failure")))
        semantic_spec = result.adjudication.get("semantic_spec")
        if semantic_spec is not None:
            question = (
                semantic_spec.question
                if hasattr(semantic_spec, "question")
                else semantic_spec.get("question", {})
            )
            polarity = (
                question.polarity
                if hasattr(question, "polarity")
                else question.get("polarity")
            )
            polarity_distribution[_status(polarity)] += 1
            parser_rows = (
                semantic_spec.diagnostics
                if hasattr(semantic_spec, "diagnostics")
                else semantic_spec.get("diagnostics", [])
            )
            parsed_option_count += len(parser_rows)
            parser_fallback_count += sum(
                bool(
                    row.fallback_used
                    if hasattr(row, "fallback_used")
                    else row.get("fallback_used")
                )
                for row in parser_rows
            )
        audit_loop = result.adjudication.get("audit_loop", {})
        retried = bool(audit_loop.get("retry_triggered"))
        audit_retry_count += int(retried)
        rounds = result.adjudication.get("audit_rounds", [])
        first_all_invalid = bool(
            rounds
            and all(
                _status(status) == BundleStatus.INVALID.value
                for status in (
                    rounds[0].bundle_statuses.values()
                    if hasattr(rounds[0], "bundle_statuses")
                    else rounds[0].get("bundle_statuses", {}).values()
                )
            )
        )
        final_has_evidence = any(
            _status(status) in {BundleStatus.FULL.value, BundleStatus.PARTIAL.value}
            for status in (
                rounds[-1].bundle_statuses.values()
                if rounds and hasattr(rounds[-1], "bundle_statuses")
                else rounds[-1].get("bundle_statuses", {}).values()
                if rounds
                else ()
            )
        )
        audit_recovery_count += int(retried and first_all_invalid and final_has_evidence)
        verdicts = result.adjudication.get("clause_verdicts", {})
        for verdict in verdicts.values():
            truth = verdict.truth if hasattr(verdict, "truth") else verdict.get("truth", "NEI")
            truth = _status(truth)
            clause_truth_distribution[truth] += 1
            evidence_ids = (
                verdict.decisive_evidence_ids
                if hasattr(verdict, "decisive_evidence_ids")
                else verdict.get("decisive_evidence_ids", [])
            )
            clause_evidence_reference_count += len(evidence_ids)
            opposing_ids = (
                verdict.opposing_evidence_ids
                if hasattr(verdict, "opposing_evidence_ids")
                else verdict.get("opposing_evidence_ids", [])
            )
            clause_opposing_reference_count += len(opposing_ids)
            rejected = (
                verdict.rejected_evidence
                if hasattr(verdict, "rejected_evidence")
                else verdict.get("rejected_evidence", [])
            )
            clause_rejected_evidence_count += len(rejected)
            nei_reason = (
                verdict.nei_reason
                if hasattr(verdict, "nei_reason")
                else verdict.get("nei_reason")
            )
            if truth == "NEI" and nei_reason:
                clause_nei_reason_distribution[str(nei_reason)] += 1
            diagnostics = (
                verdict.diagnostics
                if hasattr(verdict, "diagnostics")
                else verdict.get("diagnostics", [])
            )
            clause_schema_downgrade_count += int(bool(diagnostics))
        fusion = result.adjudication.get("evidence_fusion_diagnostics", {})
        fusion_proposal_count += int(fusion.get("proposal_count") or 0)
        fusion_evidence_count += int(fusion.get("evidence_count") or 0)
        fusion_group_count += int(fusion.get("group_count") or 0)
        fusion_merged_proposal_count += int(
            fusion.get("merged_proposal_count") or 0
        )
        fusion_group_size_distribution.update({
            str(size): int(count)
            for size, count in (
                fusion.get("group_size_distribution") or {}
            ).items()
        })
        fusion_cross_source_group_count += int(
            fusion.get("cross_source_group_count") or 0
        )
        fusion_fallback_count += int(bool(fusion.get("fallback_used")))
        fusion_vlm_skipped_count += int(bool(fusion.get("vlm_skipped")))

    report: Dict[str, Any] = {
        "total": total,
        "completed": sum(result.decision.final_answer is not None for result in results),
        "source_hypothesis_metrics": source_metrics,
        "candidate_oracle_correct": candidate_oracle_correct,
        "candidate_oracle_accuracy": _rate(candidate_oracle_correct, total),
        "candidate_disagreement_count": candidate_disagreement_count,
        "candidate_disagreement_rate": _rate(
            candidate_disagreement_count, total
        ),
        "candidate_complementarity_count": candidate_complementarity_count,
        "candidate_complementarity_rate": _rate(
            candidate_complementarity_count, total
        ),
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
        "query_polarity_distribution": dict(polarity_distribution),
        "parser_fallback_count": parser_fallback_count,
        "parser_fallback_rate": _rate(parser_fallback_count, parsed_option_count),
        "audit_retry_count": audit_retry_count,
        "audit_retry_rate": _rate(audit_retry_count, total),
        "audit_recovery_count": audit_recovery_count,
        "clause_truth_distribution": dict(clause_truth_distribution),
        "clause_nei_reason_distribution": dict(clause_nei_reason_distribution),
        "clause_evidence_reference_count": clause_evidence_reference_count,
        "clause_opposing_reference_count": clause_opposing_reference_count,
        "clause_rejected_evidence_count": clause_rejected_evidence_count,
        "clause_schema_downgrade_count": clause_schema_downgrade_count,
        "evidence_fusion_proposal_count": fusion_proposal_count,
        "evidence_fusion_count": fusion_evidence_count,
        "evidence_fusion_reduction_rate": _rate(
            fusion_proposal_count - fusion_evidence_count,
            fusion_proposal_count,
        ),
        "evidence_fusion_group_count": fusion_group_count,
        "evidence_fusion_mean_group_size": _rate(
            fusion_merged_proposal_count,
            fusion_group_count,
        ),
        "evidence_fusion_group_size_distribution": dict(
            sorted(fusion_group_size_distribution.items(), key=lambda row: int(row[0]))
        ),
        "evidence_fusion_cross_source_group_rate": _rate(
            fusion_cross_source_group_count,
            fusion_group_count,
        ),
        "evidence_fusion_fallback_count": fusion_fallback_count,
        "evidence_fusion_vlm_skipped_count": fusion_vlm_skipped_count,
        "infrastructure_failure_count": infrastructure_failures,
        "grounded_evidence_count": grounded_evidence_count,
        "grounded_evidence_rejected_count": grounded_evidence_rejected_count,
        "candidate_image_violation_count": candidate_image_violation_count,
        "parallel_timing": {
            "ea_parallel_seconds": ea_parallel_seconds,
            "ea_sequential_estimate_seconds": ea_sequential_estimate_seconds,
            "ea_speedup": _rate(
                ea_sequential_estimate_seconds, ea_parallel_seconds
            ),
            "shg_parallel_seconds": shg_parallel_seconds,
            "shg_sequential_estimate_seconds": shg_sequential_estimate_seconds,
            "shg_speedup": _rate(
                shg_sequential_estimate_seconds,
                shg_parallel_seconds,
            ),
        },
    }
    report_hook = getattr(adapter, "report_metrics", None)
    if callable(report_hook):
        report["task_metrics"] = dict(report_hook(results))
    return report
