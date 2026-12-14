from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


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


class QueryPolarity(str, Enum):
    SELECT_TRUE = "SELECT_TRUE"
    SELECT_FALSE = "SELECT_FALSE"


class ClauseTruth(str, Enum):
    ENTAILED = "ENTAILED"
    CONTRADICTED = "CONTRADICTED"
    NEI = "NEI"


class ClauseLogic(str, Enum):
    ATOMIC = "ATOMIC"
    AND_REQUIRED = "AND_REQUIRED"
    OR_ALTERNATIVE = "OR_ALTERNATIVE"
    OPTIONAL_NON_VISUAL = "OPTIONAL_NON_VISUAL"


class BundleStatus(str, Enum):
    FULL = "FULL"
    PARTIAL = "PARTIAL"
    NEI = "NEI"
    INVALID = "INVALID"


class EvidenceConfidence(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class DecisionStatus(str, Enum):
    RESOLVED_BY_EVIDENCE = "RESOLVED_BY_EVIDENCE"
    RESOLVED_BY_CONTRASTIVE = "RESOLVED_BY_CONTRASTIVE"
    RESOLVED_BY_SPECIAL_RULE = "RESOLVED_BY_SPECIAL_RULE"
    RESOLVED_BY_FORCED_CHOICE = "RESOLVED_BY_FORCED_CHOICE"
    UNRESOLVED = "UNRESOLVED"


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
class RawExperienceAudit:
    criteria: Dict[str, TransferMatch]
    admitted: bool
    reason: str = ""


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
    score: float
    matched_dimensions: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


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


@dataclass(frozen=True)
class GroundingRef:
    asset_id: str
    region_description: str
    bbox_norm: Optional[List[float]] = None

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "GroundingRef":
        bbox = payload.get("bbox_norm")
        return cls(
            asset_id=str(payload.get("asset_id") or ""),
            region_description=str(payload.get("region_description") or ""),
            bbox_norm=[float(item) for item in bbox] if isinstance(bbox, list) else None,
        )


@dataclass(frozen=True)
class GroundedEvidence:
    evidence_id: str
    content: str
    dimension: str
    groundings: List[GroundingRef]
    scope: str
    confidence: EvidenceConfidence
    ccea_eligible: bool
    evidence_type: str = "VISUAL_FACT"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "GroundedEvidence":
        confidence = str(payload.get("confidence") or EvidenceConfidence.HIGH.value)
        return cls(
            evidence_id=str(payload.get("evidence_id") or ""),
            content=str(payload.get("content") or ""),
            dimension=str(payload.get("dimension") or ""),
            groundings=[
                GroundingRef.from_dict(item)
                for item in payload.get("groundings", [])
                if isinstance(item, dict)
            ],
            scope=str(payload.get("scope") or ""),
            confidence=EvidenceConfidence(confidence),
            ccea_eligible=bool(payload.get("ccea_eligible")),
            evidence_type=str(payload.get("evidence_type") or "VISUAL_FACT"),
            metadata=(
                dict(payload.get("metadata"))
                if isinstance(payload.get("metadata"), dict)
                else {}
            ),
        )


@dataclass
class SourceEvidenceBundle:
    source: str
    evidence: List[GroundedEvidence] = field(default_factory=list)
    transfer_relations: List[Dict[str, Any]] = field(default_factory=list)
    skill_applications: List[Dict[str, Any]] = field(default_factory=list)
    digest: str = ""
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "SourceEvidenceBundle":
        return cls(
            source=str(payload.get("source") or ""),
            evidence=[
                GroundedEvidence.from_dict(item)
                for item in payload.get("evidence", [])
                if isinstance(item, dict)
            ],
            transfer_relations=[
                dict(item)
                for item in payload.get("transfer_relations", [])
                if isinstance(item, dict)
            ],
            skill_applications=[
                dict(item)
                for item in payload.get("skill_applications", [])
                if isinstance(item, dict)
            ],
            digest=str(payload.get("digest") or ""),
            diagnostics=(
                dict(payload.get("diagnostics"))
                if isinstance(payload.get("diagnostics"), dict)
                else {}
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return _serialize(asdict(self))


@dataclass
class SourceHypothesis:
    source: str
    locked_answer: Optional[AnswerValue]
    observations: List[Any] = field(default_factory=list)
    claims: List[Any] = field(default_factory=list)
    evidence_ids: List[str] = field(default_factory=list)
    evidence_bundle: Optional[SourceEvidenceBundle] = None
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
        evidence_bundle = payload.get("evidence_bundle")
        return cls(
            source=source,
            locked_answer=(
                AnswerValue.from_dict(locked_answer)
                if isinstance(locked_answer, dict)
                else None
            ),
            observations=payload.get("observations") if isinstance(payload.get("observations"), list) else [],
            claims=claims,
            evidence_ids=[str(item) for item in payload.get("evidence_ids", [])],
            evidence_bundle=(
                SourceEvidenceBundle.from_dict(evidence_bundle)
                if isinstance(evidence_bundle, dict)
                else None
            ),
            reason=str(payload.get("reason") or ""),
            provenance=payload.get("provenance") if isinstance(payload.get("provenance"), dict) else {},
            skill_ids=skill_ids,
            skill_uses=skill_uses,
            positive_ruleout_links=[str(item) for item in payload.get("positive_ruleout_links", [])],
            abstain=bool(payload.get("abstain")),
            diagnostics=[str(item) for item in payload.get("diagnostics", [])],
        )

    def to_dict(self) -> Dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(frozen=True)
class AtomicEvidence:
    evidence_id: str
    text: str
    dimension: str
    proposed_by: List[str]
    evidence_type: str = "VISUAL_FACT"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OptionClause:
    clause_id: str
    answer: str
    text: str
    logic: ClauseLogic
    source_start: int = 0
    source_end: int = 0


@dataclass(frozen=True)
class ClauseVerdict:
    clause_id: str
    truth: ClauseTruth
    decisive_evidence_ids: List[str] = field(default_factory=list)
    opposing_evidence_ids: List[str] = field(default_factory=list)
    rejected_evidence: List[Dict[str, str]] = field(default_factory=list)
    nei_reason: Optional[str] = None
    diagnostics: List[str] = field(default_factory=list)

    @property
    def evidence_ids(self) -> List[str]:
        return self.decisive_evidence_ids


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


@dataclass(frozen=True)
class SemanticSpec:
    question: QuestionSemantics
    clauses: Dict[str, List[OptionClause]]
    diagnostics: List[ClauseParseDiagnostic] = field(default_factory=list)


@dataclass
class AnswerBundle:
    answer: str
    status: BundleStatus
    entailed_clause_ids: List[str] = field(default_factory=list)
    contradicted_clause_ids: List[str] = field(default_factory=list)
    unknown_clause_ids: List[str] = field(default_factory=list)
    evidence_ids: List[str] = field(default_factory=list)
    expression_truth: ClauseTruth = ClauseTruth.NEI
    special_rule_valid: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InvalidAnswerAudit:
    answer: str
    option_text: str
    expression_truth: ClauseTruth
    reason_code: str
    failed_clauses: List[Dict[str, Any]] = field(default_factory=list)
    evidence_ids: List[str] = field(default_factory=list)
    missing_evidence_dimensions: List[str] = field(default_factory=list)


@dataclass
class AuditRoundRecord:
    round_index: int
    excluded_answers: List[str]
    hypotheses: Dict[str, SourceHypothesis]
    bundle_statuses: Dict[str, BundleStatus]
    retry_triggered: bool
    termination_reason: str
    admission: Dict[str, Any] = field(default_factory=dict)
    invalid_audits: List[InvalidAnswerAudit] = field(default_factory=list)


@dataclass
class CCEADecision:
    status: DecisionStatus
    final_answer: Optional[str]
    evidence_status: DecisionStatus
    forced_choice_used: bool = False
    tied_answers: List[str] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "CCEADecision":
        return cls(
            status=DecisionStatus(str(payload["status"])),
            final_answer=(
                str(payload["final_answer"])
                if payload.get("final_answer") is not None
                else None
            ),
            evidence_status=DecisionStatus(str(payload["evidence_status"])),
            forced_choice_used=bool(payload.get("forced_choice_used")),
            tied_answers=[str(item) for item in payload.get("tied_answers", [])],
            diagnostics=(
                dict(payload.get("diagnostics"))
                if isinstance(payload.get("diagnostics"), dict)
                else {}
            ),
        )


@dataclass
class EviScaleResult:
    sample_id: str
    gold_answer: Optional[AnswerValue]
    hypotheses: Dict[str, SourceHypothesis]
    decision: CCEADecision
    admission: Dict[str, Any] = field(default_factory=dict)
    adjudication: Dict[str, Any] = field(default_factory=dict)
    raw_calls: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "EviScaleResult":
        hypotheses = payload.get("hypotheses")
        decision = payload.get("decision")
        if not isinstance(hypotheses, dict) or not isinstance(decision, dict):
            raise ValueError("trace row is not a successful EviScaleResult")
        gold = payload.get("gold_answer")
        return cls(
            sample_id=str(payload.get("sample_id") or ""),
            gold_answer=AnswerValue.from_dict(gold) if isinstance(gold, dict) else None,
            hypotheses={
                str(source): SourceHypothesis.from_payload(str(source), row)
                for source, row in hypotheses.items()
                if isinstance(row, dict)
            },
            decision=CCEADecision.from_dict(decision),
            admission=(
                dict(payload.get("admission"))
                if isinstance(payload.get("admission"), dict)
                else {}
            ),
            adjudication=(
                dict(payload.get("adjudication"))
                if isinstance(payload.get("adjudication"), dict)
                else {}
            ),
            raw_calls=(
                dict(payload.get("raw_calls"))
                if isinstance(payload.get("raw_calls"), dict)
                else {}
            ),
        )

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

# Compatibility with previously distributed clients.
AHAResult = EviScaleResult
