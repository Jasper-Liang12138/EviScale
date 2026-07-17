from __future__ import annotations

import json
import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Tuple

from pcb_aha.adapters.task2.contracts import SkillKind


DECISION_INTENTS = (
    "component_family",
    "package_recognition",
    "application_function",
    "routing",
    "relational_structure",
)

VISUAL_PRIMITIVE_TYPES = (
    "pin_count",
    "pin_layout",
    "package_shape",
    "orientation",
    "component_form_factor",
    "salient_feature",
    "relational_structure",
    "routing_pattern",
)


@dataclass(frozen=True)
class ValidationResult:
    accepted: bool
    reasons: List[str]


@dataclass(frozen=True)
class DecisionSkillMetrics:
    heldout_samples: int
    skill_answer_accuracy: float
    unique_rescue_count: int
    incremental_oracle_gain: float
    disagreement_precision: float
    positive_applicability: float
    negative_reject_rate: float
    infrastructure_failure_count: int = 0


@dataclass(frozen=True)
class PrimitiveSkillMetrics:
    positive_examples: int
    hard_negative_examples: int
    positive_visual_clusters: int
    positive_applicability: float
    negative_reject_rate: float


def validate_decision_skill(metrics: DecisionSkillMetrics) -> ValidationResult:
    reasons = []
    if metrics.heldout_samples < 6:
        reasons.append("fewer_than_six_heldout_samples")
    if metrics.skill_answer_accuracy < 0.65:
        reasons.append("skill_answer_accuracy_below_threshold")
    if metrics.unique_rescue_count < 1:
        reasons.append("no_unique_rescue")
    if metrics.disagreement_precision < 0.50:
        reasons.append("disagreement_precision_below_threshold")
    if metrics.positive_applicability < 0.70:
        reasons.append("positive_applicability_below_threshold")
    if metrics.negative_reject_rate < 0.70:
        reasons.append("negative_reject_rate_below_threshold")
    if metrics.infrastructure_failure_count:
        reasons.append("skill_candidate_infrastructure_failure")
    return ValidationResult(not reasons, reasons)


def validate_visual_primitive(metrics: PrimitiveSkillMetrics) -> ValidationResult:
    reasons = []
    if metrics.positive_examples < 3:
        reasons.append("fewer_than_three_positive_examples")
    if metrics.hard_negative_examples < 2:
        reasons.append("fewer_than_two_hard_negatives")
    if metrics.positive_visual_clusters < 2:
        reasons.append("positives_cover_fewer_than_two_visual_clusters")
    if metrics.positive_applicability < 0.75:
        reasons.append("positive_applicability_below_threshold")
    if metrics.negative_reject_rate < 0.75:
        reasons.append("negative_reject_rate_below_threshold")
    return ValidationResult(not reasons, reasons)


def compute_decision_metrics(
    records: Iterable[Dict[str, Any]], *, negative_reject_rate: float,
) -> DecisionSkillMetrics:
    rows = list(records)
    total = len(rows)
    correct = sum(str(row.get("skill")) == str(row.get("gold")) for row in rows)
    unique_rescues = sum(
        str(row.get("skill")) == str(row.get("gold"))
        and str(row.get("baseline")) != str(row.get("gold"))
        and str(row.get("raw")) != str(row.get("gold"))
        for row in rows
    )
    disagreements = [
        row for row in rows
        if str(row.get("skill")) != str(row.get("baseline"))
        or str(row.get("skill")) != str(row.get("raw"))
    ]
    positive_applicability = sum(bool(row.get("applicable")) for row in rows)
    infrastructure_failures = sum(bool(row.get("infrastructure_failure")) for row in rows)
    return DecisionSkillMetrics(
        heldout_samples=total,
        skill_answer_accuracy=correct / total if total else 0.0,
        unique_rescue_count=unique_rescues,
        incremental_oracle_gain=unique_rescues / total if total else 0.0,
        disagreement_precision=(
            sum(str(row.get("skill")) == str(row.get("gold")) for row in disagreements)
            / len(disagreements)
            if disagreements else 0.0
        ),
        positive_applicability=positive_applicability / total if total else 0.0,
        negative_reject_rate=negative_reject_rate,
        infrastructure_failure_count=infrastructure_failures,
    )


_DECISION_PROCEDURES = {
    "component_family": {
        "visual_operation": [
            "extract visible package shape, pin count, pin layout, orientation, and salient features",
            "derive an expected visual signature independently for each current option concept",
            "compare every current option signature against the current image and select the closest complete match",
        ],
        "intermediate_concept": "option-conditioned component-family visual match",
        "option_semantics": "current option package or component family names",
    },
    "package_recognition": {
        "visual_operation": [
            "decompose every current option into visible structural, pad, pin, and relation claims",
            "verify those claims against the current image",
            "select the current option with the strongest complete structural match",
        ],
        "intermediate_concept": "option-conditioned package structure match",
        "option_semantics": "current option descriptions of package structure",
    },
    "application_function": {
        "visual_operation": [
            "infer the most specific component identity supported by current visible package evidence",
            "derive the application associated with each current option concept",
            "map the supported identity to the closest current application option",
        ],
        "intermediate_concept": "visual identity to current application mapping",
        "option_semantics": "current option functions or applications",
    },
    "routing": {
        "visual_operation": [
            "trace visible left-right and upper-lower connections, turns, and topology",
            "evaluate every current routing option against those current-image relations",
            "select the option whose stated topology or violation matches the current image",
        ],
        "intermediate_concept": "option-conditioned routing topology comparison",
        "option_semantics": "current option routing or wiring claims",
    },
    "relational_structure": {
        "visual_operation": [
            "measure current-image symmetry, relative positions, numbering, and connections",
            "compare each current option's relational claim with those measurements",
            "select the current option with the matching relation set",
        ],
        "intermediate_concept": "option-conditioned relational structure match",
        "option_semantics": "current option spatial or connection relations",
    },
}


def decision_program_template(intent: str) -> Dict[str, Any]:
    normalized = str(intent or "").strip().lower()
    if normalized not in _DECISION_PROCEDURES:
        raise ValueError(f"unsupported Decision Program intent: {intent}")
    procedure = _DECISION_PROCEDURES[normalized]
    return {
        "skill_kind": SkillKind.DECISION_PROGRAM.value,
        "question_intent": normalized,
        "option_conditioned": True,
        "input_requirements": ["current image", "current question", "current A-D options"],
        "visual_operation": list(procedure["visual_operation"]),
        "intermediate_concept": procedure["intermediate_concept"],
        "option_semantics": procedure["option_semantics"],
        "failure_boundary": [
            "required current-image fields are not visible",
            "two current options remain visually indistinguishable after the full procedure",
        ],
    }


def normalize_skill_text(value: Any) -> str:
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def infer_question_intent(question: str, options: Any = None) -> str:
    question_text = normalize_skill_text(question)
    option_rows = options if isinstance(options, (list, tuple)) else []
    option_texts = [
        normalize_skill_text(row[1] if isinstance(row, (list, tuple)) and len(row) >= 2 else row)
        for row in option_rows
    ]
    if any(term in question_text for term in ("routing", "trace", "wiring", "route")):
        return "routing"
    if any(term in question_text for term in (
        "application", "used for", "use for", "function", "purpose",
        "operating frequency", "common frequency", "most likely frequency",
    )):
        return "application_function"
    if any(term in question_text for term in (
        "which category", "what category", "belong to", "which type of component",
        "what type of component", "name of this series", "which package type",
    )):
        return "component_family"
    relational_terms = (
        "left", "right", "upper", "lower", "top", "bottom", "symmetr",
        "relative", "relation", "connect", "same number", "different number",
        "difference", "compared to", "between", "surround", "opposite",
    )
    if any(term in question_text for term in relational_terms):
        return "relational_structure"
    relational_options = sum(
        any(term in option_text for term in relational_terms)
        for option_text in option_texts
    )
    if relational_options >= 2:
        return "relational_structure"
    return "package_recognition"


def _validation_completeness(row: Dict[str, Any]) -> Tuple[int, int, float]:
    validation = row.get("validation", {}) if isinstance(row, dict) else {}
    if not isinstance(validation, dict):
        validation = {}
    populated = sum(value not in (None, "", [], {}) for value in validation.values())
    heldout = int(validation.get("heldout_samples") or len(validation.get("heldout_ids", [])))
    accuracy = float(validation.get("skill_answer_accuracy") or 0.0)
    return populated, heldout, accuracy


def deduplicate_skill_cards(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_id: Dict[str, Tuple[int, Dict[str, Any]]] = {}
    order: List[str] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        skill_id = str(row.get("skill_id") or "").strip()
        if not skill_id:
            continue
        if skill_id not in by_id:
            order.append(skill_id)
            by_id[skill_id] = (index, row)
            continue
        current = by_id[skill_id][1]
        if _validation_completeness(row) > _validation_completeness(current):
            by_id[skill_id] = (index, row)

    output: List[Dict[str, Any]] = []
    seen_procedures = set()
    seen_concepts = set()
    for skill_id in order:
        row = by_id[skill_id][1]
        metadata = row.get("metadata", {}) if isinstance(row.get("metadata"), dict) else {}
        procedure = normalize_skill_text(
            metadata.get("visual_operation") or metadata.get("reasoning_template")
        )
        concept = normalize_skill_text(metadata.get("intermediate_concept"))
        if procedure and procedure in seen_procedures:
            continue
        if concept and concept in seen_concepts:
            continue
        output.append(row)
        if procedure:
            seen_procedures.add(procedure)
        if concept:
            seen_concepts.add(concept)
    return output


def duplicate_skill_id_count(rows: Iterable[Dict[str, Any]]) -> int:
    identifiers = [str(row.get("skill_id") or "") for row in rows if isinstance(row, dict)]
    return len(identifiers) - len(set(identifiers))


def _strip_training_targets(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_training_targets(item)
            for key, item in value.items()
            if key not in {"target_concept", "target_application", "correct_option_text", "answer_letter"}
        }
    if isinstance(value, list):
        return [_strip_training_targets(item) for item in value]
    return value


def build_v42_bank_payload(
    accepted: Iterable[Dict[str, Any]], *, rejected: Iterable[Dict[str, Any]],
) -> Dict[str, Any]:
    accepted_rows = [_strip_training_targets(deepcopy(row)) for row in accepted]
    deduplicated = deduplicate_skill_cards(accepted_rows)
    rejected_rows = [_strip_training_targets(deepcopy(row)) for row in rejected]
    type_distribution = Counter(
        str(row.get("metadata", {}).get("skill_kind") or "UNKNOWN")
        for row in deduplicated
    )
    return {
        "version": "v4.2",
        "skills": deduplicated,
        "rejected_skills": rejected_rows,
        "build_summary": {
            "accepted_before_deduplication": len(accepted_rows),
            "accepted": len(deduplicated),
            "rejected": len(rejected_rows),
            "duplicate_skill_id_count": duplicate_skill_id_count(deduplicated),
            "bank_type_distribution": dict(type_distribution),
        },
    }
