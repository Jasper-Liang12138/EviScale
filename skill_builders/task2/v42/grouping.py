from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
import hashlib
import re
from typing import Any, Callable, Dict, Iterable, List


@dataclass
class SkillCardV4:
    skill_id: str
    primitive_type: str
    positive_example_ids: List[str]
    hard_negative_example_ids: List[str]
    positive_cluster_ids: List[str]
    positive_pass_rate: float
    negative_reject_rate: float
    option_mapping_accuracy: float


@dataclass
class SkillValidation:
    accepted: bool
    reasons: List[str]


PRIMITIVE_FIELDS = (
    "package_shape",
    "pin_count",
    "pin_layout",
    "orientation",
    "component_form_factor",
    "salient_features",
    "relational_structure",
    "routing_pattern",
    "target_concept",
    "target_application",
)

PRIMITIVE_ALIASES = {
    "salient_features": "salient_feature",
    "target_concept": "component_identity",
    "target_application": "application_mapping",
}


def _normalized_value(value: Any) -> str:
    if isinstance(value, list):
        return " | ".join(sorted({str(item).strip().lower() for item in value if str(item).strip()}))
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def stable_skill_id(group: Dict[str, Any]) -> str:
    primitive_type = re.sub(r"[^a-z0-9]+", "-", _normalized_value(group.get("primitive_type"))).strip("-") or "other"
    primitive_value = re.sub(r"[^a-z0-9]+", "-", _normalized_value(group.get("primitive_value"))).strip("-")[:32] or "unknown"
    identity = "|".join(
        _normalized_value(group.get(field))
        for field in ("intent", "primitive_type", "primitive_value")
    )
    digest = hashlib.sha1(identity.encode("utf-8")).hexdigest()[:8]
    return f"v4-{primitive_type}-{primitive_value}-{digest}"


def build_primitive_rows(samples: Iterable[Any], signatures: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for sample in samples:
        signature = signatures.get(str(sample.sample_id), {})
        intent = partition_question_intent(str(sample.question or ""))
        subcluster = "::".join(
            _normalized_value(signature.get(field)) or "unknown"
            for field in ("package_shape", "pin_count", "component_form_factor")
        )
        for field in PRIMITIVE_FIELDS:
            raw_value = signature.get(field)
            values = raw_value if isinstance(raw_value, list) else [raw_value]
            for item in values:
                value = _normalized_value(item)
                if not value or value == "unknown":
                    continue
                rows.append({
                    "sample_id": str(sample.sample_id),
                    "intent": intent,
                    "primitive_type": PRIMITIVE_ALIASES.get(field, field),
                    "primitive_value": value,
                    "subcluster": subcluster,
                })
    return rows


def deduplicate_skill_rows(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    output = []
    seen = set()
    for row in rows:
        metadata = row.get("metadata", {})
        key = (
            _normalized_value(metadata.get("primitive_type")),
            _normalized_value(metadata.get("visual_operation")),
            _normalized_value(metadata.get("intermediate_concept")),
        )
        if key in seen:
            continue
        seen.add(key)
        output.append(row)
    return output


def validate_skill_card(card: SkillCardV4) -> SkillValidation:
    reasons = []
    if len(set(card.positive_example_ids)) < 3:
        reasons.append("fewer_than_three_positive_examples")
    if len(set(card.hard_negative_example_ids)) < 2:
        reasons.append("fewer_than_two_hard_negatives")
    if len(set(card.positive_cluster_ids)) < 2:
        reasons.append("positives_cover_fewer_than_two_subclusters")
    if card.positive_pass_rate < 0.70:
        reasons.append("positive_pass_rate_below_threshold")
    if card.negative_reject_rate < 0.70:
        reasons.append("negative_reject_rate_below_threshold")
    if card.option_mapping_accuracy < 0.65:
        reasons.append("option_mapping_accuracy_below_threshold")
    return SkillValidation(not reasons, reasons)


def partition_question_intent(question: str) -> str:
    text = str(question or "").lower()
    if any(term in text for term in ["routing", "trace", "wiring", "route"]):
        return "routing"
    if any(term in text for term in ["relation", "symmetr", "left-right", "upper-lower"]):
        return "relational_structure"
    if any(term in text for term in ["arrang", "pin layout", "how are the pins", "number of pins"]):
        return "pin_layout"
    if any(term in text for term in ["orientation", "direction", "vertical", "horizontal"]):
        return "orientation"
    if any(term in text for term in ["application", "used for", "function", "purpose"]):
        return "application_function"
    if any(term in text for term in ["label", "notch", "mark", "silkscreen"]):
        return "salient_feature"
    if any(term in text for term in ["family", "category", "component type"]):
        return "component_family"
    return "package_recognition"


def build_induction_groups(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    data = list(rows)
    grouped = defaultdict(list)
    for row in data:
        grouped[(row.get("intent"), row.get("primitive_type"), row.get("primitive_value"))].append(row)
    output = []
    for (intent, primitive_type, primitive_value), positives in grouped.items():
        positive_ids = [str(row.get("sample_id")) for row in positives]
        subclusters = {str(row.get("subcluster")) for row in positives}
        if len(positive_ids) < 3 or len(subclusters) < 2:
            continue
        negatives = [
            row for row in data
            if row.get("intent") == intent
            and row.get("primitive_type") == primitive_type
            and row.get("primitive_value") != primitive_value
        ]
        negative_ids = [str(row.get("sample_id")) for row in negatives[:4]]
        if len(negative_ids) < 2:
            continue
        output.append({
            "intent": intent, "primitive_type": primitive_type, "primitive_value": primitive_value,
            "positive_ids": positive_ids, "hard_negative_ids": negative_ids,
            "positive_subclusters": sorted(subclusters),
        })
    output.sort(key=lambda row: (str(row["intent"]), str(row["primitive_type"]), str(row["primitive_value"])))
    return output


def validated_bank_payload(cards: Iterable[SkillCardV4], metadata_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    accepted = []
    rejected = []
    for card in cards:
        validation = validate_skill_card(card)
        row = {"skill_id": card.skill_id, "metadata": metadata_by_id.get(card.skill_id, {}), "validation": {"accepted":validation.accepted, "reasons":validation.reasons}}
        (accepted if validation.accepted else rejected).append(row)
    return {"version":"v4.1", "skills":deduplicate_skill_rows(accepted), "rejected_skills":rejected}


def build_validated_skill_bank(
    groups: Iterable[Dict[str, Any]],
    *,
    induce: Callable[[Dict[str, Any]], Dict[str, Any]],
    validate: Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, float]],
) -> Dict[str, Any]:
    accepted, rejected = [], []
    for group in groups:
        metadata = induce(group)
        skill_id = str(metadata.get("skill_id") or "")
        if not skill_id:
            rejected.append({"group":group, "reasons":["induction_missing_skill_id"]})
            continue
        scores = validate(metadata, group)
        card = SkillCardV4(
            skill_id=skill_id,
            primitive_type=str(group.get("primitive_type") or "other"),
            positive_example_ids=list(group.get("positive_ids", [])),
            hard_negative_example_ids=list(group.get("hard_negative_ids", [])),
            positive_cluster_ids=list(group.get("positive_subclusters", [])),
            positive_pass_rate=float(scores.get("positive_pass_rate", 0.0)),
            negative_reject_rate=float(scores.get("negative_reject_rate", 0.0)),
            option_mapping_accuracy=float(scores.get("option_mapping_accuracy", 0.0)),
        )
        result = validate_skill_card(card)
        row = {"skill_id":skill_id, "metadata":metadata, "validation":card.__dict__ | {"accepted":result.accepted, "reasons":result.reasons}}
        (accepted if result.accepted else rejected).append(row)
    return {"version":"v4.1", "skills":accepted, "rejected_skills":rejected}
