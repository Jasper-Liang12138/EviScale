from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, List, Mapping, Tuple

from pcb_aha.contracts import AtomicObservation, ObservationStatus


class EvidenceScope(str, Enum):
    SHARED = "SHARED"
    PRIVATE = "PRIVATE"


@dataclass(frozen=True)
class PrivateEvidenceView:
    source: str
    evidence_ids: Tuple[str, ...]
    evidence_rows: Tuple[AtomicObservation, ...]
    source_trace_digest: str


def shared_evidence_view(
    verified_observations: Iterable[AtomicObservation],
) -> List[AtomicObservation]:
    return [
        observation
        for observation in verified_observations
        if observation.status is ObservationStatus.VERIFIED
    ]


def _active_card(card: Any) -> bool:
    if isinstance(card, Mapping):
        answer = card.get("locked_answer") or card.get("answer")
        abstain = bool(card.get("abstain"))
    else:
        answer = (
            getattr(card, "locked_answer", None)
            or getattr(card, "answer", None)
        )
        abstain = bool(getattr(card, "abstain", False))
    return bool(answer) and not abstain


def private_evidence_views(
    cards: Mapping[str, Any],
    verified_observations: Iterable[AtomicObservation],
    source_trace_digest: str,
) -> List[PrivateEvidenceView]:
    observations = list(verified_observations)
    views: List[PrivateEvidenceView] = []
    for source, card in cards.items():
        if not _active_card(card):
            continue
        evidence_rows = tuple(
            observation
            for observation in observations
            if observation.status is ObservationStatus.VERIFIED
            and source in observation.proposed_by
        )
        views.append(PrivateEvidenceView(
            source=source,
            evidence_ids=tuple(row.observation_id for row in evidence_rows),
            evidence_rows=evidence_rows,
            source_trace_digest=source_trace_digest,
        ))
    return views


def assert_private_view_integrity(
    views: Iterable[PrivateEvidenceView],
    verified_observations: Iterable[AtomicObservation],
) -> None:
    observations = list(verified_observations)
    observation_ids = [observation.observation_id for observation in observations]
    if len(observation_ids) != len(set(observation_ids)):
        raise ValueError("duplicate observation_id in verified_observations")
    observations_by_id = {
        observation.observation_id: observation
        for observation in observations
    }
    for view in views:
        if len(view.evidence_ids) != len(set(view.evidence_ids)):
            raise ValueError(f"duplicate evidence_id for source {view.source}")
        if len(view.evidence_ids) != len(view.evidence_rows):
            raise ValueError(f"evidence ids and rows differ for source {view.source}")
        for evidence_id, evidence_row in zip(view.evidence_ids, view.evidence_rows):
            if evidence_id != evidence_row.observation_id:
                raise ValueError(f"unknown observation reference: {evidence_id}")
            observation = observations_by_id.get(evidence_id)
            if observation is None:
                raise ValueError(f"unknown observation: {evidence_id}")
            if evidence_row.status is not ObservationStatus.VERIFIED:
                raise ValueError(f"observation is not VERIFIED: {evidence_id}")
            if view.source not in evidence_row.proposed_by:
                raise ValueError(
                    f"observation provenance is incompatible with source "
                    f"{view.source}: {evidence_id}"
                )
            if evidence_row is not observation:
                raise ValueError(
                    f"observation is not the canonical instance: {evidence_id}"
                )
