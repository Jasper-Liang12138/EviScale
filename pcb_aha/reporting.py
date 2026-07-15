from __future__ import annotations

import json
from dataclasses import asdict
from collections import Counter
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable

from .contracts import BundleStatus, DecisionStatus, AHAResult


def append_result_trace(path: Path, result: AHAResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _jsonable(asdict(result))
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")


def summarize_results(results: Iterable[AHAResult]) -> Dict[str, Any]:
    rows = list(results)
    total = len(rows)
    sources = ("baseline", "raw", "skill")
    def evidence_answer(row: AHAResult):
        if row.decision.evidence_status is DecisionStatus.UNRESOLVED:
            return None
        return row.decision.final_answer

    correct = sum(evidence_answer(row) == row.gold_answer for row in rows)
    strict_correct = sum(row.decision.final_answer == row.gold_answer for row in rows)
    oracle = sum(any(card.locked_answer == row.gold_answer for card in row.hypotheses.values()) for row in rows)
    gaps = [
        {"sample_id": row.sample_id, "gold": row.gold_answer, "final": evidence_answer(row)}
        for row in rows
        if any(card.locked_answer == row.gold_answer for card in row.hypotheses.values())
        and evidence_answer(row) != row.gold_answer
    ]
    candidate_correct = {
        source: sum(
            row.hypotheses.get(source) is not None
            and row.hypotheses[source].locked_answer == row.gold_answer
            for row in rows
        )
        for source in sources
    }
    skill_active = [row for row in rows if row.hypotheses.get("skill") and row.hypotheses["skill"].locked_answer]
    raw_transfer_used = sum(bool(row.admission.get("raw_transfer_used")) for row in rows)
    all_agree = 0
    candidate_disagreements = 0
    complementary = 0
    bundle_status_counts = Counter({status.value: 0 for status in BundleStatus})
    independent_argument_counts = []
    contrastive_attempts = 0
    contrastive_successes = 0
    normal_skill_rows = []
    forced_skill_rows = []
    invalid_e_repairs = 0
    invalid_e_repair_failures = 0
    unverified_e_candidates = 0
    clause_parser_fallbacks = 0
    alignment_audits = 0
    alignment_audit_changes = 0
    alignment_audit_failures = 0
    primary_alignment_failures = 0
    infrastructure_failures = 0
    select_true_count = 0
    select_false_count = 0
    forced_choice_rows = []
    baseline_raw_oracle_count = 0
    skill_unique_correct_count = 0
    skill_disagreement_rows = []
    skill_baseline_agreements = 0
    skill_raw_agreements = 0
    decision_skill_activations = 0
    primitive_only_admissions = 0
    skill_e_count = 0
    all_e_candidate_count = 0
    retrieved_type_distribution = Counter()
    admitted_type_distribution = Counter()
    intent_coverage: Dict[str, Counter] = {}
    oracle_miss_cases = []
    duplicate_skill_ids = 0
    bank_type_distribution: Dict[str, int] = {}
    for row in rows:
        active_answers = [card.locked_answer for card in row.hypotheses.values() if card.locked_answer]
        candidate_disagreements += int(len(set(active_answers)) >= 2)
        if len(active_answers) == len(sources) and len(set(active_answers)) == 1:
            all_agree += 1
        correctness = [answer == row.gold_answer for answer in active_answers]
        if any(correctness) and not all(correctness):
            complementary += 1
        bundles = row.adjudication.get("bundles", {})
        for bundle in bundles.values():
            raw_status = bundle.status if hasattr(bundle, "status") else bundle.get("status")
            status = raw_status.value if isinstance(raw_status, BundleStatus) else str(raw_status)
            if status in bundle_status_counts:
                bundle_status_counts[status] += 1
        alignment = row.adjudication.get("final_alignment", {})
        arguments = alignment.get("arguments", []) if isinstance(alignment, dict) else []
        independent_argument_counts.append(len(arguments))
        if row.decision.status in {DecisionStatus.RESOLVED_BY_CONTRASTIVE, DecisionStatus.UNRESOLVED} and row.decision.tied_answers:
            contrastive_attempts += 1
            contrastive_successes += row.decision.status is DecisionStatus.RESOLVED_BY_CONTRASTIVE
        diagnostics = row.adjudication.get("diagnostics", {})
        alignment_audits += int(bool(diagnostics.get("alignment_audit_used")))
        alignment_audit_changes += int(bool(diagnostics.get("alignment_audit_changed")))
        alignment_audit_failures += int(
            diagnostics.get("alignment_audit_parse_failure_count", 0)
        )
        primary_alignment_failures += int(
            diagnostics.get("primary_alignment_parse_failure_count", 0)
        )
        infrastructure_failures += int(bool(diagnostics.get("infrastructure_failure")))
        clause_parser_fallbacks += sum(
            int(bool(item.fallback_used if hasattr(item, "fallback_used") else item.get("fallback_used")))
            for item in row.adjudication.get("clause_diagnostics", [])
        )
        skill = row.hypotheses.get("skill")
        baseline = row.hypotheses.get("baseline")
        raw = row.hypotheses.get("raw")
        if skill is not None:
            mode = str(skill.provenance.get("skill_admission_mode") or "")
            if mode == "NORMAL":
                normal_skill_rows.append(row)
            elif mode == "FORCED":
                forced_skill_rows.append(row)
            invalid_e_repairs += int(bool(skill.provenance.get("invalid_e_repair_used")))
            invalid_e_repair_failures += int(bool(skill.provenance.get("invalid_e_repair_failed")))
            unverified_e_candidates += int(bool(skill.provenance.get("unverified_e_candidate")))
            skill_e_count += int(skill.locked_answer == "E")
            skill_baseline_agreements += int(
                baseline is not None and skill.locked_answer == baseline.locked_answer
            )
            skill_raw_agreements += int(raw is not None and skill.locked_answer == raw.locked_answer)
            if (
                (baseline is not None and skill.locked_answer != baseline.locked_answer)
                or (raw is not None and skill.locked_answer != raw.locked_answer)
            ):
                skill_disagreement_rows.append(row)
        baseline_raw_correct = any(
            candidate is not None and candidate.locked_answer == row.gold_answer
            for candidate in (baseline, raw)
        )
        baseline_raw_oracle_count += int(baseline_raw_correct)
        unique_skill_correct = bool(
            skill is not None
            and skill.locked_answer == row.gold_answer
            and not baseline_raw_correct
        )
        skill_unique_correct_count += int(unique_skill_correct)
        all_e_candidate_count += int(
            bool(row.hypotheses)
            and all(card.locked_answer == "E" for card in row.hypotheses.values())
        )
        retrieved_types = [str(item) for item in row.admission.get("retrieved_skill_types", [])]
        admitted_types = [str(item) for item in row.admission.get("admitted_skill_types", [])]
        retrieved_type_distribution.update(retrieved_types)
        admitted_type_distribution.update(admitted_types)
        has_decision = "DECISION_PROGRAM" in admitted_types
        has_primitive = "VISUAL_PRIMITIVE" in admitted_types
        decision_skill_activations += int(has_decision)
        primitive_only_admissions += int(has_primitive and not has_decision)
        duplicate_skill_ids = max(
            duplicate_skill_ids,
            int(row.admission.get("duplicate_skill_id_count") or 0),
        )
        if isinstance(row.admission.get("bank_type_distribution"), dict):
            bank_type_distribution = {
                str(key): int(value)
                for key, value in row.admission["bank_type_distribution"].items()
            }
        intent = str(row.admission.get("question_intent") or "unknown")
        coverage = intent_coverage.setdefault(intent, Counter())
        coverage["samples"] += 1
        coverage["decision_retrieved"] += int("DECISION_PROGRAM" in retrieved_types)
        coverage["decision_admitted"] += int(has_decision)
        coverage["skill_correct"] += int(skill is not None and skill.locked_answer == row.gold_answer)
        coverage["skill_unique_correct"] += int(unique_skill_correct)
        if not any(card.locked_answer == row.gold_answer for card in row.hypotheses.values()):
            oracle_miss_cases.append({
                "sample_id": row.sample_id,
                "question_intent": intent,
                "gold": row.gold_answer,
                "gold_option_text": row.admission.get("gold_option_text", ""),
                "retrieved_decision_skill": row.admission.get("retrieved_decision_skill_ids", []),
                "admitted_primitives": row.admission.get("admitted_primitive_skill_ids", []),
                "skill_answer": skill.locked_answer if skill is not None else None,
                "baseline_answer": baseline.locked_answer if baseline is not None else None,
                "raw_answer": raw.locked_answer if raw is not None else None,
                "failure_stage": row.admission.get("skill_failure_stage", "candidate_generation"),
            })
        query_mode = row.adjudication.get("query_mode")
        query_value = query_mode.value if isinstance(query_mode, Enum) else str(query_mode or "")
        select_true_count += int(query_value == "SELECT_TRUE")
        select_false_count += int(query_value == "SELECT_FALSE")
        if row.decision.forced_choice_used:
            forced_choice_rows.append(row)
    unresolved_count = sum(evidence_answer(row) is None for row in rows)
    experience_admission_metrics = {
        "raw_transfer_use_rate": raw_transfer_used / total if total else 0.0,
        "raw_fallback_rate": (total - raw_transfer_used) / total if total else 0.0,
        "normal_skill_admission_rate": len(normal_skill_rows) / total if total else 0.0,
        "forced_skill_admission_rate": len(forced_skill_rows) / total if total else 0.0,
    }
    source_hypothesis_metrics = {
        "candidate_accuracy": {
            source: candidate_correct[source] / total if total else 0.0
            for source in sources
        },
        "candidate_oracle_accuracy": oracle / total if total else 0.0,
        "candidate_disagreement_rate": candidate_disagreements / total if total else 0.0,
        "candidate_complementarity_rate": complementary / total if total else 0.0,
    }
    return {
        "total": total,
        "ccea_accuracy": correct / total if total else 0.0,
        "candidate_oracle_accuracy": oracle / total if total else 0.0,
        "baseline_raw_oracle": baseline_raw_oracle_count / total if total else 0.0,
        "skill_unique_correct_count": skill_unique_correct_count,
        "skill_marginal_oracle_gain": skill_unique_correct_count / total if total else 0.0,
        "skill_disagreement_precision": (
            sum(
                row.hypotheses.get("skill") is not None
                and row.hypotheses["skill"].locked_answer == row.gold_answer
                for row in skill_disagreement_rows
            ) / len(skill_disagreement_rows)
            if skill_disagreement_rows else 0.0
        ),
        "skill_answer_agreement_with_baseline": (
            skill_baseline_agreements / total if total else 0.0
        ),
        "skill_answer_agreement_with_raw": (
            skill_raw_agreements / total if total else 0.0
        ),
        "decision_skill_activation_rate": (
            decision_skill_activations / total if total else 0.0
        ),
        "primitive_only_admission_count": primitive_only_admissions,
        "duplicate_skill_id_count": duplicate_skill_ids,
        "bank_type_distribution": bank_type_distribution,
        "retrieved_type_distribution": dict(retrieved_type_distribution),
        "admitted_type_distribution": dict(admitted_type_distribution),
        "intent_to_skill_coverage": {
            intent: dict(counts) for intent, counts in sorted(intent_coverage.items())
        },
        "skill_e_count": skill_e_count,
        "all_e_candidate_count": all_e_candidate_count,
        "oracle_miss_cases": oracle_miss_cases,
        "ccea_oracle_gap": (oracle - correct) / total if total else 0.0,
        "ccea_oracle_gap_cases": gaps,
        "ccea_unresolved_rate": unresolved_count / total if total else 0.0,
        "strict_answer_accuracy": strict_correct / total if total else 0.0,
        "experience_admission_metrics": experience_admission_metrics,
        "source_hypothesis_metrics": source_hypothesis_metrics,
        "candidate_accuracy": {
            source: candidate_correct[source] / total if total else 0.0
            for source in sources
        },
        "raw_transfer_use_rate": raw_transfer_used / total if total else 0.0,
        "raw_fallback_rate": (total - raw_transfer_used) / total if total else 0.0,
        "skill_activation_rate": len(skill_active) / total if total else 0.0,
        "skill_abstain_rate": (total - len(skill_active)) / total if total else 0.0,
        "skill_active_accuracy": (
            sum(row.hypotheses["skill"].locked_answer == row.gold_answer for row in skill_active)
            / len(skill_active)
            if skill_active else 0.0
        ),
        "normal_admission_rate": len(normal_skill_rows) / total if total else 0.0,
        "forced_admission_rate": len(forced_skill_rows) / total if total else 0.0,
        "normal_skill_accuracy": (
            sum(row.hypotheses["skill"].locked_answer == row.gold_answer for row in normal_skill_rows)
            / len(normal_skill_rows) if normal_skill_rows else 0.0
        ),
        "forced_skill_accuracy": (
            sum(row.hypotheses["skill"].locked_answer == row.gold_answer for row in forced_skill_rows)
            / len(forced_skill_rows) if forced_skill_rows else 0.0
        ),
        "forced_skill_correct_count": sum(
            row.hypotheses["skill"].locked_answer == row.gold_answer for row in forced_skill_rows
        ),
        "invalid_e_repair_count": invalid_e_repairs,
        "invalid_e_repair_failed_count": invalid_e_repair_failures,
        "unverified_e_candidate_count": unverified_e_candidates,
        "all_candidate_agreement_rate": all_agree / total if total else 0.0,
        "candidate_disagreement_rate": candidate_disagreements / total if total else 0.0,
        "candidate_complementarity_rate": complementary / total if total else 0.0,
        "bundle_status_counts": dict(bundle_status_counts),
        "independent_argument_count_mean": (
            sum(independent_argument_counts) / total if total else 0.0
        ),
        "contrastive_tie_count": contrastive_attempts,
        "contrastive_tie_success_rate": (
            contrastive_successes / contrastive_attempts if contrastive_attempts else 0.0
        ),
        "unresolved_count": unresolved_count,
        "forced_choice_count": len(forced_choice_rows),
        "forced_choice_rate": len(forced_choice_rows) / total if total else 0.0,
        "forced_choice_accuracy": (
            sum(row.decision.final_answer == row.gold_answer for row in forced_choice_rows)
            / len(forced_choice_rows) if forced_choice_rows else 0.0
        ),
        "forced_choice_cases": [
            {
                "sample_id": row.sample_id,
                "gold": row.gold_answer,
                "final": row.decision.final_answer,
                "tied_answers": list(row.decision.tied_answers),
                "observation": row.decision.diagnostics.get("forced_choice", {}).get("observation", ""),
                "reason": row.decision.diagnostics.get("forced_choice", {}).get("reason", ""),
            }
            for row in forced_choice_rows
        ],
        "e_rate": sum(row.decision.final_answer == "E" for row in rows) / total if total else 0.0,
        "clause_parser_fallback_count": clause_parser_fallbacks,
        "alignment_audit_count": alignment_audits,
        "alignment_audit_rate": alignment_audits / total if total else 0.0,
        "alignment_audit_changed_count": alignment_audit_changes,
        "alignment_audit_changed_rate": (
            alignment_audit_changes / alignment_audits if alignment_audits else 0.0
        ),
        "alignment_audit_parse_failure_count": alignment_audit_failures,
        "primary_alignment_parse_failure_count": primary_alignment_failures,
        "query_mode_select_true_count": select_true_count,
        "query_mode_select_false_count": select_false_count,
        "infrastructure_failure_count": infrastructure_failures,
        "results": [_jsonable(asdict(row)) for row in rows],
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value
