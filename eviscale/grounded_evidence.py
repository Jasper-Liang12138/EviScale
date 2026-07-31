from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict
from typing import Any, Dict, Mapping, Sequence

from eviscale.budgeting import estimate_text_tokens
from eviscale.contracts import (
    EvidenceConfidence,
    GroundedEvidence,
    GroundingRef,
    SourceEvidenceBundle,
)


MAX_EVIDENCE_PER_SOURCE = 5
MAX_EVIDENCE_TOKENS = 60
_LOCAL_ID = re.compile(r"^E[1-5]$")
_ANSWER_LANGUAGE = re.compile(
    r"\b(correct|final)\s+answer\b|\bchoose\s+(the\s+)?option\b",
    re.IGNORECASE,
)


def source_grounded_schema(
    *,
    source: str,
    allowed_asset_ids: Sequence[str],
    allowed_answers: Sequence[str],
) -> Dict[str, Any]:
    evidence_types = ["VISUAL_FACT"]
    if source == "raw":
        evidence_types.append("RAW_TRANSFER")
    elif source == "skill":
        evidence_types.append("SKILL_APPLICATION")
    answer_value: Dict[str, Any] = {"type": "string", "minLength": 1}
    if allowed_answers:
        answer_value["enum"] = list(allowed_answers)
    grounding = {
        "type": "object",
        "additionalProperties": False,
        "required": ["asset_id", "region_description", "bbox_norm"],
        "properties": {
            "asset_id": {"type": "string", "enum": list(allowed_asset_ids)},
            "region_description": {"type": "string", "minLength": 1},
            "bbox_norm": {
                "anyOf": [
                    {"type": "null"},
                    {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {"type": "number", "minimum": 0, "maximum": 1},
                    },
                ]
            },
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["answer", "evidence"],
        "properties": {
            "answer": {"anyOf": [{"type": "null"}, answer_value]},
            "evidence": {
                "type": "array",
                "maxItems": MAX_EVIDENCE_PER_SOURCE,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "local_id",
                        "evidence_type",
                        "content",
                        "dimension",
                        "groundings",
                        "transfer_condition",
                        "transfer_limit",
                        "skill_id",
                        "applicability",
                        "failure_boundary",
                    ],
                    "properties": {
                        "local_id": {
                            "type": "string",
                            "enum": [f"E{index}" for index in range(1, 6)],
                        },
                        "evidence_type": {"type": "string", "enum": evidence_types},
                        "content": {"type": "string", "minLength": 1},
                        "dimension": {"type": "string", "minLength": 1},
                        "groundings": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 3,
                            "items": grounding,
                        },
                        "transfer_condition": {"type": "string"},
                        "transfer_limit": {"type": "string"},
                        "skill_id": {"type": "string"},
                        "applicability": {
                            "type": "string",
                            "enum": ["", "APPLICABLE", "UNCERTAIN", "REJECT"],
                        },
                        "failure_boundary": {"type": "string"},
                    },
                },
            },
        },
    }


def _bbox(value: Any) -> list[float] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError("bbox_norm must contain four coordinates")
    coordinates = [float(item) for item in value]
    x1, y1, x2, y2 = coordinates
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError("bbox_norm coordinates are invalid")
    return coordinates


def _stable_id(
    sample_id: str,
    source: str,
    evidence_type: str,
    content: str,
    dimension: str,
    groundings: Sequence[GroundingRef],
    metadata: Mapping[str, Any],
) -> str:
    material = json.dumps(
        {
            "sample_id": sample_id,
            "source": source,
            "evidence_type": evidence_type,
            "content": content,
            "dimension": dimension,
            "groundings": [asdict(row) for row in groundings],
            "metadata": dict(metadata),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return "GE_" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def parse_source_evidence(
    *,
    sample_id: str,
    source: str,
    payload: Mapping[str, Any],
    allowed_asset_ids: Sequence[str],
    current_asset_ids: Sequence[str],
) -> SourceEvidenceBundle:
    allowed = set(allowed_asset_ids)
    current = set(current_asset_ids)
    raw_items = payload.get("evidence")
    if not isinstance(raw_items, list):
        raise ValueError("evidence must be an array")
    if len(raw_items) > MAX_EVIDENCE_PER_SOURCE:
        raise ValueError("source returned more than five evidence items")
    local_ids: set[str] = set()
    evidence: list[GroundedEvidence] = []
    rejected: list[Dict[str, Any]] = []
    transfer_relations: list[Dict[str, Any]] = []
    skill_applications: list[Dict[str, Any]] = []
    for index, raw in enumerate(raw_items):
        try:
            if not isinstance(raw, Mapping):
                raise ValueError("evidence item must be an object")
            local_id = str(raw.get("local_id") or "").strip().upper()
            if not _LOCAL_ID.fullmatch(local_id) or local_id in local_ids:
                raise ValueError("local_id must be a unique E1-E5 identifier")
            content = re.sub(r"\s+", " ", str(raw.get("content") or "").strip())
            if not content:
                raise ValueError("empty content")
            if estimate_text_tokens(content) > MAX_EVIDENCE_TOKENS:
                raise ValueError("content exceeds sixty tokens")
            if _ANSWER_LANGUAGE.search(content):
                raise ValueError("answer-directed language")
            dimension = str(raw.get("dimension") or "").strip()
            if not dimension:
                raise ValueError("dimension is required")
            evidence_type = str(raw.get("evidence_type") or "").strip().upper()
            allowed_types = {
                "baseline": {"VISUAL_FACT"},
                "raw": {"VISUAL_FACT", "RAW_TRANSFER"},
                "skill": {"VISUAL_FACT", "SKILL_APPLICATION"},
            }.get(source)
            if allowed_types is None or evidence_type not in allowed_types:
                raise ValueError("unsupported evidence_type for source")
            raw_groundings = raw.get("groundings")
            if not isinstance(raw_groundings, list) or not raw_groundings:
                raise ValueError("groundings are required")
            groundings: list[GroundingRef] = []
            for grounding in raw_groundings:
                if not isinstance(grounding, Mapping):
                    raise ValueError("grounding must be an object")
                asset_id = str(grounding.get("asset_id") or "")
                region = str(grounding.get("region_description") or "").strip()
                if asset_id not in allowed or not region:
                    raise ValueError("grounding references an invalid asset")
                groundings.append(
                    GroundingRef(asset_id, region, _bbox(grounding.get("bbox_norm")))
                )
            if not any(row.asset_id in current for row in groundings):
                raise ValueError("every answer-supporting evidence needs current grounding")
            metadata: Dict[str, Any] = {"local_id": local_id}
            if evidence_type == "VISUAL_FACT":
                if any(row.asset_id not in current for row in groundings):
                    raise ValueError("VISUAL_FACT must be grounded only in the current input")
            elif evidence_type == "RAW_TRANSFER":
                transfer_condition = str(raw.get("transfer_condition") or "").strip()
                transfer_limit = str(raw.get("transfer_limit") or "").strip()
                if not transfer_condition or not transfer_limit:
                    raise ValueError("RAW_TRANSFER requires condition and limit")
                metadata.update({
                    "transfer_condition": transfer_condition,
                    "transfer_limit": transfer_limit,
                })
                transfer_relations.append({
                    "local_id": local_id,
                    "content": content,
                    **metadata,
                })
            else:
                skill_id = str(raw.get("skill_id") or "").strip()
                applicability = str(raw.get("applicability") or "").strip().upper()
                failure_boundary = str(raw.get("failure_boundary") or "").strip()
                if not skill_id or applicability != "APPLICABLE" or not failure_boundary:
                    raise ValueError(
                        "SKILL_APPLICATION requires an applicable Skill and failure boundary"
                    )
                if any(row.asset_id not in current for row in groundings):
                    raise ValueError("SKILL_APPLICATION must use current-input grounding")
                metadata.update({
                    "skill_id": skill_id,
                    "applicability": applicability,
                    "failure_boundary": failure_boundary,
                })
                skill_applications.append({
                    "local_id": local_id,
                    "content": content,
                    **metadata,
                })
            identifier = _stable_id(
                sample_id,
                source,
                evidence_type,
                content,
                dimension,
                groundings,
                metadata,
            )
            evidence.append(GroundedEvidence(
                identifier,
                content,
                dimension,
                groundings,
                dimension,
                EvidenceConfidence.HIGH,
                True,
                evidence_type,
                metadata,
            ))
            local_ids.add(local_id)
        except (TypeError, ValueError) as error:
            rejected.append({"index": index, "reason": str(error)})
    canonical = json.dumps(
        [asdict(row) for row in evidence],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return SourceEvidenceBundle(
        source=source,
        evidence=evidence,
        transfer_relations=transfer_relations,
        skill_applications=skill_applications,
        digest=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        diagnostics={
            "returned_count": len(raw_items),
            "accepted_count": len(evidence),
            "ccea_eligible_count": len(evidence),
            "all_evidence_supports_answer": True,
            "rejected": rejected,
        },
    )
