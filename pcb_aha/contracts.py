from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


LEGAL_ANSWERS = {"A", "B", "C", "D", "E"}


def _normalize_content(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip()).lower()


def _serialize(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {key: _serialize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize(item) for item in value]
    return value


class Modality(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


class AnswerMode(str, Enum):
    FREE_FORM = "free_form"
    MULTIPLE_CHOICE = "multiple_choice"


@dataclass(frozen=True)
class TaskCapabilities:
    modalities: tuple[Modality, ...]
    answer_mode: AnswerMode

    def to_dict(self) -> Dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class MediaAsset:
    asset_id: str
    modality: Modality
    uri: str
    mime_type: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class AnswerOption:
    option_id: str
    content: str
    media_assets: tuple[MediaAsset, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class AnswerValue:
    answer_id: str
    content: str
    option_id: Optional[str] = None

    def __post_init__(self) -> None:
        if self.option_id is not None:
            if self.answer_id != self.option_id:
                raise ValueError("MCQ answer_id must equal option_id")
            return
        normalized_content = _normalize_content(self.content)
        expected_id = hashlib.sha256(normalized_content.encode("utf-8")).hexdigest()
        if self.answer_id != expected_id:
            raise ValueError("QA answer_id must be the SHA-256 of normalized content")
        object.__setattr__(self, "content", normalized_content)

    @classmethod
    def for_qa(cls, content: str) -> "AnswerValue":
        normalized = _normalize_content(content)
        answer_id = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        return cls(answer_id=answer_id, content=normalized)

    @classmethod
    def for_option(cls, option: AnswerOption) -> "AnswerValue":
        return cls(
            answer_id=option.option_id,
            content=option.content,
            option_id=option.option_id,
        )

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "AnswerValue":
        return cls(
            answer_id=str(payload["answer_id"]),
            content=str(payload["content"]),
            option_id=(
                str(payload["option_id"])
                if payload.get("option_id") is not None
                else None
            ),
        )

    def to_dict(self) -> Dict[str, Optional[str]]:
        return _serialize(asdict(self))


class TransferMatch(str, Enum):
    YES = "yes"
    PARTIAL = "partial"
    NO = "no"


class GateDecision(str, Enum):
    APPLICABLE = "APPLICABLE"
    UNCERTAIN = "UNCERTAIN"
    REJECT = "REJECT"


class FailureBoundaryStatus(str, Enum):
    CLEAR = "CLEAR"
    TRIGGERED = "TRIGGERED"
    UNKNOWN = "UNKNOWN"


class AdmissionMode(str, Enum):
    NONE = "NONE"
    NORMAL = "NORMAL"
    FORCED = "FORCED"


class SkillKind(str, Enum):
    DECISION_PROGRAM = "DECISION_PROGRAM"
    VISUAL_PRIMITIVE = "VISUAL_PRIMITIVE"


class ObservationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    REFUTED = "REFUTED"
    UNKNOWN = "UNKNOWN"


class QueryPolarity(str, Enum):
    SELECT_TRUE = "SELECT_TRUE"
    SELECT_FALSE = "SELECT_FALSE"


class ClauseStatus(str, Enum):
    SUPPORTS = "SUPPORTS"
    REFUTES = "REFUTES"
    NEI = "NEI"


class ClauseLogic(str, Enum):
    AND_REQUIRED = "AND_REQUIRED"
    OR_ALTERNATIVE = "OR_ALTERNATIVE"
    OPTIONAL_NON_VISUAL = "OPTIONAL_NON_VISUAL"


class BundleStatus(str, Enum):
    FULL = "FULL"
    PARTIAL = "PARTIAL"
    INVALID = "INVALID"


class DecisionStatus(str, Enum):
    RESOLVED_BY_EVIDENCE = "RESOLVED_BY_EVIDENCE"
    RESOLVED_BY_CONTRASTIVE = "RESOLVED_BY_CONTRASTIVE"
    RESOLVED_BY_SPECIAL_RULE = "RESOLVED_BY_SPECIAL_RULE"
    RESOLVED_BY_E_GATE = "RESOLVED_BY_E_GATE"
    RESOLVED_BY_FORCED_CHOICE = "RESOLVED_BY_FORCED_CHOICE"
    UNRESOLVED = "UNRESOLVED"


def normalize_answer(value: Any) -> Optional[str]:
    answer = str(value or "").strip().upper()
    return answer if answer in LEGAL_ANSWERS else None


@dataclass(frozen=True)
class InferenceInput:
    sample_id: str
    task: str
    question: str
    capabilities: TaskCapabilities
    media_assets: tuple[MediaAsset, ...] = ()
    options: tuple[AnswerOption, ...] = ()
    split: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class ProblemInstance:
    sample_id: str
    task: str
    question: str
    capabilities: TaskCapabilities
    media_assets: tuple[MediaAsset, ...] = ()
    options: tuple[AnswerOption, ...] = ()
    gold_answer: Optional[AnswerValue] = None
    split: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_inference_input(self) -> InferenceInput:
        return InferenceInput(
            sample_id=self.sample_id,
            task=self.task,
            question=self.question,
            capabilities=self.capabilities,
            media_assets=self.media_assets,
            options=self.options,
            split=self.split,
            metadata=dict(self.metadata),
        )

    def to_dict(self) -> Dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class CandidateExpression:
    source: str
    answer: Optional[AnswerValue]
    reason: str = ""
    evidence: tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class ExperienceRecord:
    experience_id: str
    problem: InferenceInput
    answer: AnswerValue
    candidate: Optional[CandidateExpression] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class TransferCriterion:
    name: str
    score: float
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class AdmittedExperience:
    experience: ExperienceRecord
    criteria: tuple[TransferCriterion, ...]
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _serialize(asdict(self))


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
class AdmissionResult:
    raw_experiences: List[AdmittedExperience] = field(default_factory=list)
    admitted_skills: List[Dict[str, Any]] = field(default_factory=list)
    audits: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)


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


@dataclass(frozen=True)
class SkillUse:
    skill_id: str
    observed_fields: List[str]
    operation_result: str
    intermediate_concept: str
    mapped_option: str

    @classmethod
    def from_payload(cls, payload: Dict[str, Any]) -> "SkillUse":
        return cls(
            skill_id=str(payload.get("skill_id") or ""),
            observed_fields=[str(item) for item in payload.get("observed_fields", [])],
            operation_result=str(payload.get("operation_result") or ""),
            intermediate_concept=str(payload.get("intermediate_concept") or ""),
            mapped_option=str(payload.get("mapped_option") or "").strip().upper(),
        )


@dataclass
class SourceHypothesis:
    source: str
    locked_answer: Optional[AnswerValue]
    observations: List[Any] = field(default_factory=list)
    claims: List[Any] = field(default_factory=list)
    reason: str = ""
    provenance: Dict[str, Any] = field(default_factory=dict)
    skill_ids: List[str] = field(default_factory=list)
    skill_uses: List[SkillUse] = field(default_factory=list)
    positive_ruleout_links: List[str] = field(default_factory=list)
    abstain: bool = False
    diagnostics: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.locked_answer is not None and not isinstance(self.locked_answer, AnswerValue):
            raise TypeError("locked_answer must be an AnswerValue or None")

    @classmethod
    def from_payload(cls, source: str, payload: Dict[str, Any]) -> "SourceHypothesis":
        claims = payload.get("claims") if isinstance(payload.get("claims"), list) else []
        if not claims and payload.get("claim"):
            claims = [{"id": "C1", "text": str(payload["claim"]), "supports": []}]
        skill_uses = [
            SkillUse.from_payload(item)
            for item in payload.get("skill_uses", [])
            if isinstance(item, dict)
        ]
        skill_ids = [str(item) for item in payload.get("skill_ids", [])]
        if not skill_ids:
            skill_ids = list(dict.fromkeys(use.skill_id for use in skill_uses if use.skill_id))
        locked_answer = payload.get("locked_answer")
        return cls(
            source=source,
            locked_answer=(
                AnswerValue.from_dict(locked_answer)
                if isinstance(locked_answer, dict)
                else None
            ),
            observations=payload.get("observations") if isinstance(payload.get("observations"), list) else [],
            claims=claims,
            reason=str(payload.get("reason") or ""),
            provenance=payload.get("provenance") if isinstance(payload.get("provenance"), dict) else {},
            skill_ids=skill_ids,
            skill_uses=skill_uses,
            positive_ruleout_links=[str(item) for item in payload.get("positive_ruleout_links", [])],
            abstain=bool(payload.get("abstain")),
        )

    def to_dict(self) -> Dict[str, Any]:
        return _serialize(asdict(self))


@dataclass
class AtomicObservation:
    observation_id: str
    text: str
    dimension: str
    proposed_by: List[str]
    status: ObservationStatus = ObservationStatus.UNKNOWN
    visible_evidence: str = ""


@dataclass
class OptionClause:
    clause_id: str
    answer: str
    text: str
    logic: ClauseLogic


@dataclass(frozen=True)
class QuestionSemantics:
    polarity: QueryPolarity
    polarity_rule: str


@dataclass
class ClauseParseDiagnostic:
    answer: str
    fallback_used: bool = False
    fallback_reason: str = ""
    rejected_parts: List[str] = field(default_factory=list)


@dataclass
class EvidenceArgument:
    argument_id: str
    observation_ids: List[str]
    dimension: str
    answer: str
    clause_id: str
    short_claim: str = ""


@dataclass
class AnswerBundle:
    answer: str
    status: BundleStatus
    supported_clause_ids: List[str] = field(default_factory=list)
    refuted_clause_ids: List[str] = field(default_factory=list)
    unknown_clause_ids: List[str] = field(default_factory=list)
    argument_ids: List[str] = field(default_factory=list)
    special_rule_valid: bool = False
    e_gate_valid: bool = False


@dataclass
class CCEADecision:
    status: DecisionStatus
    final_answer: Optional[str]
    evidence_status: DecisionStatus
    forced_choice_used: bool = False
    tied_answers: List[str] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AHAResult:
    sample_id: str
    gold_answer: Optional[AnswerValue]
    hypotheses: Dict[str, SourceHypothesis]
    decision: CCEADecision
    admission: Dict[str, Any] = field(default_factory=dict)
    adjudication: Dict[str, Any] = field(default_factory=dict)
    raw_calls: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _serialize(asdict(self))


@dataclass
class SkillBankArtifact:
    schema_version: str
    builder_id: str
    builder_version: str
    task: str
    source_manifest_hash: str
    build_config: Dict[str, Any]
    skills: List[Dict[str, Any]]
    validation_summary: Dict[str, Any] = field(default_factory=dict)
    provenance: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_payload(cls, payload: Dict[str, Any]) -> "SkillBankArtifact":
        required = {
            "schema_version", "builder_id", "builder_version", "task",
            "source_manifest_hash", "build_config", "skills",
            "validation_summary", "provenance",
        }
        missing = sorted(required - set(payload))
        if missing:
            raise ValueError(f"invalid SkillBankArtifact; missing: {', '.join(missing)}")
        if not isinstance(payload.get("skills"), list):
            raise ValueError("invalid SkillBankArtifact; skills must be a list")
        return cls(
            schema_version=str(payload["schema_version"]),
            builder_id=str(payload["builder_id"]),
            builder_version=str(payload["builder_version"]),
            task=str(payload["task"]),
            source_manifest_hash=str(payload["source_manifest_hash"]),
            build_config=payload.get("build_config") if isinstance(payload.get("build_config"), dict) else {},
            skills=payload["skills"],
            validation_summary=payload.get("validation_summary") if isinstance(payload.get("validation_summary"), dict) else {},
            provenance=payload.get("provenance") if isinstance(payload.get("provenance"), dict) else {},
        )

    def to_payload(self) -> Dict[str, Any]:
        return asdict(self)
