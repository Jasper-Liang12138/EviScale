from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence

from eviscale.contracts import AtomicEvidence, SourceHypothesis


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _normalized_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).lower()


@dataclass(frozen=True)
class EvidenceProposal:
    proposal_id: str
    text: str
    dimension: str
    source: str
    source_evidence_id: str = ""
    evidence_type: str = "VISUAL_FACT"
    metadata: Dict[str, Any] | None = None

    def prompt_payload(self) -> Dict[str, str]:
        return {
            "id": self.proposal_id,
            "text": self.text,
            "dimension": self.dimension,
            "evidence_type": self.evidence_type,
        }


@dataclass(frozen=True)
class EvidenceFusionResult:
    evidence: list[AtomicEvidence]
    fusion_plan: Dict[str, Any]
    fusion_map: Dict[str, Any]
    diagnostics: Dict[str, Any]


def collect_evidence_proposals(
    sample_id: str,
    hypotheses: Mapping[str, SourceHypothesis],
) -> list[EvidenceProposal]:
    raw: list[tuple[str, str, str, int, str, str, Dict[str, Any]]] = []
    for source, hypothesis in hypotheses.items():
        bundle = getattr(hypothesis, "evidence_bundle", None)
        if bundle is not None:
            source_evidence = [
                {
                    "text": row.content,
                    "dimension": row.dimension,
                    "evidence_id": row.evidence_id,
                    "evidence_type": row.evidence_type,
                    "metadata": dict(row.metadata),
                }
                for row in bundle.evidence
                if row.ccea_eligible
            ]
        else:
            source_evidence = (
                hypothesis.observations
                if hasattr(hypothesis, "observations")
                else hypothesis.get("observations", [])
            )
        for index, value in enumerate(source_evidence):
            text = (
                str(value.get("text") or "")
                if isinstance(value, Mapping)
                else str(value or "")
            ).strip()
            if not text:
                continue
            dimension = (
                str(value.get("dimension") or value.get("type") or "other")
                if isinstance(value, Mapping)
                else "other"
            )
            source_evidence_id = (
                str(value.get("evidence_id") or "")
                if isinstance(value, Mapping)
                else ""
            )
            evidence_type = (
                str(value.get("evidence_type") or "VISUAL_FACT")
                if isinstance(value, Mapping)
                else "VISUAL_FACT"
            )
            metadata = (
                dict(value.get("metadata") or {})
                if isinstance(value, Mapping)
                else {}
            )
            raw.append((
                text,
                dimension,
                str(source),
                index,
                source_evidence_id,
                evidence_type,
                metadata,
            ))

    raw.sort(key=lambda row: (
        _digest(f"{sample_id}\0{row[0]}\0{row[1]}"),
        row[2],
        row[3],
    ))
    occurrences: Dict[tuple[str, str], int] = {}
    proposals: list[EvidenceProposal] = []
    for text, dimension, source, _, source_evidence_id, evidence_type, metadata in raw:
        key = (text, dimension)
        occurrence = occurrences.get(key, 0)
        occurrences[key] = occurrence + 1
        proposal_id = "evidence_" + _digest(
            f"{sample_id}\0{text}\0{dimension}\0{occurrence}"
        )[:12]
        proposals.append(EvidenceProposal(
            proposal_id=proposal_id,
            text=text,
            dimension=dimension,
            source=source,
            source_evidence_id=source_evidence_id,
            evidence_type=evidence_type,
            metadata=metadata,
        ))
    return sorted(proposals, key=lambda row: row.proposal_id)


def evidence_fusion_schema(proposal_ids: Sequence[str]) -> Dict[str, Any]:
    identifiers = list(proposal_ids)
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["merge_groups"],
        "properties": {
            "merge_groups": {
                "type": "array",
                "description": (
                    "Disjoint groups whose members are pairwise exact paraphrases "
                    "of one complete visual proposition. Omit uncertain groups."
                ),
                "maxItems": len(identifiers) // 2,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["member_ids"],
                    "properties": {
                        "member_ids": {
                            "type": "array",
                            "description": (
                                "Input IDs expressing the same complete proposition; "
                                "each ID may occur in at most one group."
                            ),
                            "minItems": 2,
                            "maxItems": len(identifiers),
                            "items": {
                                "type": "string",
                                "enum": identifiers,
                            },
                        }
                    },
                },
            }
        },
    }


def _validated_groups(
    proposals: Sequence[EvidenceProposal],
    payload: Mapping[str, Any],
) -> list[list[str]]:
    if set(payload) != {"merge_groups"}:
        raise ValueError("fusion plan must contain only merge_groups")
    raw_groups = payload.get("merge_groups")
    if not isinstance(raw_groups, list):
        raise ValueError("merge_groups must be an array")
    valid_ids = {row.proposal_id for row in proposals}
    used_ids: set[str] = set()
    groups: list[list[str]] = []
    for raw in raw_groups:
        if not isinstance(raw, Mapping) or set(raw) != {"member_ids"}:
            raise ValueError("each merge group must contain only member_ids")
        member_ids = [str(value) for value in raw.get("member_ids", [])]
        if len(member_ids) < 2 or len(set(member_ids)) != len(member_ids):
            raise ValueError("merge groups require at least two unique members")
        if any(value not in valid_ids for value in member_ids):
            raise ValueError("merge group references an unknown evidence proposal")
        if used_ids & set(member_ids):
            raise ValueError("merge groups must be mutually disjoint")
        member_types = {
            row.evidence_type
            for row in proposals
            if row.proposal_id in set(member_ids)
        }
        if len(member_types) != 1:
            raise ValueError("merge groups cannot cross evidence types")
        used_ids.update(member_ids)
        groups.append(sorted(member_ids))
    return sorted(groups, key=lambda group: tuple(group))


def _canonical(
    members: Sequence[EvidenceProposal],
) -> EvidenceProposal:
    return sorted(
        members,
        key=lambda row: (
            -len(row.text),
            _digest(_normalized_text(row.text)),
            row.proposal_id,
        ),
    )[0]


def apply_evidence_fusion(
    sample_id: str,
    proposals: Sequence[EvidenceProposal],
    payload: Mapping[str, Any],
    *,
    fallback_reason: str = "",
) -> EvidenceFusionResult:
    proposal_by_id = {row.proposal_id: row for row in proposals}
    fallback_used = bool(fallback_reason)
    try:
        groups = [] if fallback_used else _validated_groups(proposals, payload)
    except (TypeError, ValueError) as error:
        groups = []
        fallback_used = True
        fallback_reason = str(error)

    used_ids = {value for group in groups for value in group}
    units = [
        [proposal_by_id[value] for value in group]
        for group in groups
    ]
    units.extend(
        [row] for row in proposals if row.proposal_id not in used_ids
    )
    prepared = []
    for members in units:
        canonical = _canonical(members)
        prepared.append((
            _digest(f"{sample_id}\0{canonical.text}"),
            canonical,
            list(members),
        ))
    prepared.sort(key=lambda row: row[0])

    evidence: list[AtomicEvidence] = []
    fusion_map: Dict[str, Any] = {}
    cross_source_group_count = 0
    for _, canonical, members in prepared:
        evidence_id = f"AE{len(evidence) + 1}"
        sources = sorted({row.source for row in members})
        member_ids = sorted(row.proposal_id for row in members)
        evidence.append(AtomicEvidence(
            evidence_id,
            canonical.text,
            canonical.dimension,
            sources,
            canonical.evidence_type,
            dict(canonical.metadata or {}),
        ))
        fusion_map[evidence_id] = {
            "canonical_proposal_id": canonical.proposal_id,
            "member_ids": member_ids,
            "sources": sources,
            "source_evidence_ids": sorted(
                row.source_evidence_id for row in members if row.source_evidence_id
            ),
            "dimensions": sorted({row.dimension for row in members}),
            "evidence_type": canonical.evidence_type,
            "metadata": dict(canonical.metadata or {}),
        }
        cross_source_group_count += int(len(members) > 1 and len(sources) > 1)

    group_sizes = [len(group) for group in groups]
    proposal_count = len(proposals)
    output_count = len(evidence)
    diagnostics = {
        "proposal_count": proposal_count,
        "evidence_count": output_count,
        "group_count": len(groups),
        "merged_proposal_count": sum(group_sizes),
        "reduction_count": proposal_count - output_count,
        "reduction_rate": (
            (proposal_count - output_count) / proposal_count
            if proposal_count
            else 0.0
        ),
        "mean_group_size": (
            sum(group_sizes) / len(group_sizes) if group_sizes else 0.0
        ),
        "group_size_distribution": {
            str(size): group_sizes.count(size) for size in sorted(set(group_sizes))
        },
        "cross_source_group_count": cross_source_group_count,
        "cross_source_group_rate": (
            cross_source_group_count / len(groups) if groups else 0.0
        ),
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
    }
    return EvidenceFusionResult(
        evidence=evidence,
        fusion_plan={"merge_groups": [
            {"member_ids": group} for group in groups
        ]},
        fusion_map=fusion_map,
        diagnostics=diagnostics,
    )
