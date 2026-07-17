from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from pcb_aha.contracts import (
    AdmissionMode,
    FailureBoundaryStatus,
    GateDecision,
    TransferMatch,
)


class SkillKind(str, Enum):
    DECISION_PROGRAM = "DECISION_PROGRAM"
    VISUAL_PRIMITIVE = "VISUAL_PRIMITIVE"


@dataclass
class VisualCase:
    sample_id: str
    image_path: str
    historical_question: Optional[str] = None
    historical_options: Any = None
    historical_answer: Optional[str] = None
    visual_signature: Dict[str, Any] = field(default_factory=dict)
    retrieval: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RawExperienceAudit:
    same_question_intent: TransferMatch
    same_visual_pattern: TransferMatch
    same_option_semantics: TransferMatch
    transfer_decision: str
    reason: str = ""


@dataclass
class FilteredVisualCase(VisualCase):
    raw_transfer_used: bool = False
    blocked_fields: List[str] = field(default_factory=list)
    partial_fields: List[str] = field(default_factory=list)


@dataclass
class SkillAdmissionAudit:
    skill_id: str
    gate_decision: GateDecision
    failure_boundary_status: FailureBoundaryStatus
    matched_visual_fields: List[str]
    question_relevance: str
    required_evidence_present: str
    schema_match_score: float
    option_mapping_possible: str = "partial"
    gate_reason: str = ""
    visual_pattern_match: str = "partial"
    missing_required_fields: List[str] = field(default_factory=list)
    violated_failure_boundaries: List[str] = field(default_factory=list)
    admission_mode: AdmissionMode = AdmissionMode.NONE
    forced_score: int = 0
    forced_reason: str = ""
    retrieval_rank: int = 0
    skill_kind: SkillKind = SkillKind.DECISION_PROGRAM
