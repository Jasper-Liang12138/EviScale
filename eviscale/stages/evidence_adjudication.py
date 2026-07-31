from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

from ..contracts import (
    AnswerBundle,
    AtomicEvidence,
    BundleStatus,
    CCEADecision,
    ClauseLogic,
    ClauseTruth,
    DecisionStatus,
    InferenceInput,
    InvalidAnswerAudit,
    OptionClause,
    QueryPolarity,
    QuestionSemantics,
    SourceHypothesis,
    ClauseVerdict,
)


def _truth(value: Any) -> ClauseTruth:
    try:
        return value if isinstance(value, ClauseTruth) else ClauseTruth(str(value).upper())
    except ValueError:
        return ClauseTruth.NEI


def _verdict(value: Any, clause_id: str) -> ClauseVerdict:
    if isinstance(value, ClauseVerdict):
        return value
    if not isinstance(value, Mapping):
        return ClauseVerdict(clause_id, ClauseTruth.NEI, nei_reason="INSUFFICIENT_EVIDENCE")
    return ClauseVerdict(
        clause_id=clause_id,
        truth=_truth(value.get("truth")),
        decisive_evidence_ids=[
            str(item)
            for item in value.get(
                "decisive_evidence_ids", value.get("evidence_ids", [])
            )
        ],
        opposing_evidence_ids=[
            str(item) for item in value.get("opposing_evidence_ids", [])
        ],
        rejected_evidence=[
            dict(item) for item in value.get("rejected_evidence", [])
            if isinstance(item, Mapping)
        ],
        nei_reason=(str(value.get("nei_reason")) if value.get("nei_reason") else None),
    )


NEI_REASONS = {
    "NO_RELEVANT_EVIDENCE",
    "INSUFFICIENT_EVIDENCE",
    "GENUINE_VISUAL_AMBIGUITY",
    "UNRESOLVED_CONFLICT",
    "INCOMPLETE_COMPOUND_CLAUSE",
}
REJECTION_REASONS = {
    "IMAGE_REFUTED",
    "CONDITION_UNMET",
    "FAILURE_BOUNDARY_TRIGGERED",
    "NOT_RELEVANT",
    "UNSUPPORTED_RELATION",
}


def parse_clause_verdict(
    payload: Mapping[str, Any],
    *,
    clause_id: str,
    evidence_ids: Set[str],
) -> ClauseVerdict:
    diagnostics: List[str] = []
    returned_clause_id = str(payload.get("clause_id") or "")
    if returned_clause_id != clause_id:
        diagnostics.append("invalid_clause_id")
    truth = _truth(payload.get("truth"))

    def validated_ids(key: str) -> List[str]:
        raw = payload.get(key)
        if not isinstance(raw, list):
            diagnostics.append(f"invalid_{key}")
            return []
        values = [str(item) for item in raw]
        if len(values) != len(set(values)) or any(item not in evidence_ids for item in values):
            diagnostics.append(f"invalid_{key}")
            return []
        return values

    decisive = validated_ids("decisive_evidence_ids")
    opposing = validated_ids("opposing_evidence_ids")
    rejected_rows = payload.get("rejected_evidence")
    rejected: List[Dict[str, str]] = []
    if not isinstance(rejected_rows, list):
        diagnostics.append("invalid_rejected_evidence")
    else:
        seen_rejected: Set[str] = set()
        for row in rejected_rows:
            if not isinstance(row, Mapping):
                diagnostics.append("invalid_rejected_evidence")
                continue
            identifier = str(row.get("evidence_id") or "")
            reason = str(row.get("reason_code") or "")
            if (
                identifier not in evidence_ids
                or identifier in seen_rejected
                or reason not in REJECTION_REASONS
            ):
                diagnostics.append("invalid_rejected_evidence")
                continue
            seen_rejected.add(identifier)
            rejected.append({"evidence_id": identifier, "reason_code": reason})
    rejected_ids = {row["evidence_id"] for row in rejected}
    if rejected_ids & set(decisive):
        diagnostics.append("evidence_role_overlap")
    nei_reason = payload.get("nei_reason")
    nei_reason = str(nei_reason) if nei_reason is not None else None
    if truth is ClauseTruth.NEI:
        if nei_reason not in NEI_REASONS:
            diagnostics.append("invalid_nei_reason")
    elif not decisive:
        diagnostics.append("non_nei_without_decisive_evidence")
    elif nei_reason is not None:
        diagnostics.append("non_nei_with_nei_reason")
    if diagnostics:
        return ClauseVerdict(
            clause_id,
            ClauseTruth.NEI,
            nei_reason="SCHEMA_DOWNGRADE",
            diagnostics=diagnostics,
        )
    return ClauseVerdict(
        clause_id,
        truth,
        decisive,
        opposing,
        rejected,
        nei_reason,
        [],
    )


def parse_clause_verdicts(
    payload: Mapping[str, Any],
    *,
    clauses: Mapping[str, Sequence[OptionClause]],
    evidence_ids: Set[str],
) -> Dict[str, ClauseVerdict]:
    expected = {
        clause.clause_id
        for option_clauses in clauses.values()
        for clause in option_clauses
    }
    results = payload.get("results") if isinstance(payload, Mapping) else None
    if not isinstance(results, list):
        raise ValueError("clause verdict payload requires a results array")
    parsed: Dict[str, ClauseVerdict] = {}
    for raw in results:
        if not isinstance(raw, Mapping):
            continue
        clause_id = str(raw.get("clause_id") or "")
        if clause_id not in expected or clause_id in parsed:
            continue
        normalized = dict(raw)
        normalized.setdefault(
            "decisive_evidence_ids", normalized.pop("evidence_ids", [])
        )
        normalized["decisive_evidence_ids"] = [
            str(item)
            for item in normalized.get("decisive_evidence_ids", [])
            if str(item) in evidence_ids
        ]
        normalized.setdefault("opposing_evidence_ids", [])
        normalized.setdefault("rejected_evidence", [])
        normalized.setdefault(
            "nei_reason",
            "INSUFFICIENT_EVIDENCE"
            if _truth(normalized.get("truth")) is ClauseTruth.NEI
            else None,
        )
        parsed[clause_id] = parse_clause_verdict(
            normalized,
            clause_id=clause_id,
            evidence_ids=evidence_ids,
        )
    return {
        clause_id: parsed.get(
            clause_id,
            ClauseVerdict(
                clause_id,
                ClauseTruth.NEI,
                nei_reason="SCHEMA_DOWNGRADE",
                diagnostics=["missing_clause_verdict"],
            ),
        )
        for clause_id in sorted(expected)
    }


def clause_verdict_schema(
    clause_id: str,
    evidence_ids: Sequence[str],
) -> Dict[str, Any]:
    evidence = list(evidence_ids)
    evidence_items: Dict[str, Any] = {"type": "string"}
    if evidence:
        evidence_items["enum"] = evidence
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "clause_id",
            "truth",
            "decisive_evidence_ids",
            "opposing_evidence_ids",
            "rejected_evidence",
            "nei_reason",
        ],
        "properties": {
            "clause_id": {"type": "string", "enum": [clause_id]},
            "truth": {
                "type": "string",
                "enum": ["ENTAILED", "CONTRADICTED", "NEI"],
            },
            "decisive_evidence_ids": {
                "type": "array",
                "maxItems": len(evidence),
                "items": evidence_items,
            },
            "opposing_evidence_ids": {
                "type": "array",
                "maxItems": len(evidence),
                "items": evidence_items,
            },
            "rejected_evidence": {
                "type": "array",
                "maxItems": len(evidence),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["evidence_id", "reason_code"],
                    "properties": {
                        "evidence_id": evidence_items,
                        "reason_code": {
                            "type": "string",
                            "enum": sorted(REJECTION_REASONS),
                        },
                    },
                },
            },
            "nei_reason": {
                "anyOf": [
                    {"type": "null"},
                    {"type": "string", "enum": sorted(NEI_REASONS)},
                ]
            },
        },
    }


def _expression_truth(
    option_clauses: Sequence[OptionClause],
    verdicts: Mapping[str, Any],
) -> ClauseTruth:
    if not option_clauses:
        return ClauseTruth.NEI
    statuses = [
        _verdict(verdicts.get(clause.clause_id), clause.clause_id).truth
        for clause in option_clauses
    ]
    if option_clauses[0].logic is ClauseLogic.OR_ALTERNATIVE:
        if ClauseTruth.ENTAILED in statuses:
            return ClauseTruth.ENTAILED
        if all(status is ClauseTruth.CONTRADICTED for status in statuses):
            return ClauseTruth.CONTRADICTED
        return ClauseTruth.NEI
    if ClauseTruth.CONTRADICTED in statuses:
        return ClauseTruth.CONTRADICTED
    if all(status is ClauseTruth.ENTAILED for status in statuses):
        return ClauseTruth.ENTAILED
    return ClauseTruth.NEI


def build_answer_bundles(
    proposed_answers: Set[str],
    clauses: Mapping[str, List[OptionClause]],
    verdicts: Mapping[str, Any],
    *,
    semantics: Optional[QuestionSemantics] = None,
) -> Dict[str, AnswerBundle]:
    bundles: Dict[str, AnswerBundle] = {}
    semantics = semantics or QuestionSemantics(QueryPolarity.SELECT_TRUE, "default_select_true")
    for answer in proposed_answers:
        option_clauses = clauses.get(answer, [])
        entailed, contradicted, unknown, evidence = [], [], [], []
        for clause in option_clauses:
            verdict = _verdict(verdicts.get(clause.clause_id), clause.clause_id)
            evidence.extend(verdict.decisive_evidence_ids)
            if verdict.truth is ClauseTruth.ENTAILED:
                entailed.append(clause.clause_id)
            elif verdict.truth is ClauseTruth.CONTRADICTED:
                contradicted.append(clause.clause_id)
            else:
                unknown.append(clause.clause_id)
        expression_truth = _expression_truth(option_clauses, verdicts)
        if semantics.polarity is QueryPolarity.SELECT_TRUE:
            if expression_truth is ClauseTruth.CONTRADICTED:
                status = BundleStatus.INVALID
            elif expression_truth is ClauseTruth.ENTAILED:
                status = BundleStatus.FULL
            elif entailed:
                status = BundleStatus.PARTIAL
            else:
                status = BundleStatus.NEI
        else:
            if expression_truth is ClauseTruth.CONTRADICTED:
                status = BundleStatus.FULL
            elif expression_truth is ClauseTruth.ENTAILED:
                status = BundleStatus.INVALID
            elif contradicted:
                status = BundleStatus.PARTIAL
            else:
                status = BundleStatus.NEI
        bundles[answer] = AnswerBundle(
            answer=answer,
            status=status,
            entailed_clause_ids=entailed,
            contradicted_clause_ids=contradicted,
            unknown_clause_ids=unknown,
            evidence_ids=list(dict.fromkeys(evidence)),
            expression_truth=expression_truth,
        )
    return bundles


def build_invalid_answer_audits(
    query: InferenceInput,
    *,
    proposed_answers: Set[str],
    bundles: Mapping[str, AnswerBundle],
    clauses: Mapping[str, List[OptionClause]],
    verdicts: Mapping[str, Any],
    hypotheses: Mapping[str, SourceHypothesis],
    evidence: Sequence[AtomicEvidence],
    semantics: QuestionSemantics,
) -> List[InvalidAnswerAudit]:
    options = {option.option_id: option.content for option in query.options}
    evidence_by_id = {row.evidence_id: row for row in evidence}
    opposite_truth = (
        ClauseTruth.CONTRADICTED
        if semantics.polarity is QueryPolarity.SELECT_TRUE
        else ClauseTruth.ENTAILED
    )
    audits: List[InvalidAnswerAudit] = []
    for answer in sorted(proposed_answers):
        bundle = bundles.get(answer)
        if bundle is None or bundle.status is not BundleStatus.INVALID:
            continue
        review_answers = [answer]
        if bundle.metadata.get("grounded_invalid"):
            review_answers = list(bundle.metadata.get("grounded_invalid_answers") or ())
        elif bundle.expression_truth is not opposite_truth:
            continue
        failed_clauses: List[Dict[str, Any]] = []
        all_evidence_ids: List[str] = []
        for review_answer in review_answers:
            for clause in clauses.get(review_answer, []):
                verdict = _verdict(verdicts.get(clause.clause_id), clause.clause_id)
                ids = [
                    item
                    for item in verdict.decisive_evidence_ids
                    if item in evidence_by_id
                ]
                if verdict.truth is not opposite_truth or not ids:
                    continue
                all_evidence_ids.extend(ids)
                failed_clauses.append({
                    "clause_id": clause.clause_id,
                    "answer": review_answer,
                    "source_start": clause.source_start,
                    "source_end": clause.source_end,
                    "source_span": clause.text,
                    "truth": verdict.truth.value,
                    "evidence_ids": list(dict.fromkeys(ids)),
                })
        if not failed_clauses:
            continue
        audits.append(InvalidAnswerAudit(
            answer=answer,
            option_text=str(options.get(answer) or ""),
            expression_truth=bundle.expression_truth,
            reason_code="grounded_counterevidence",
            failed_clauses=failed_clauses,
            evidence_ids=list(dict.fromkeys(all_evidence_ids)),
            missing_evidence_dimensions=[],
        ))
    return audits


def select_by_evidence(
    bundles: Mapping[str, Any], *, proposed_answers: Set[str], special_candidate_ids: Set[str] | None = None,
) -> CCEADecision:
    special_candidate_ids = set(special_candidate_ids or ())

    def status_of(bundle: Any) -> BundleStatus:
        value = bundle.status if hasattr(bundle, "status") else bundle.get("status")
        return value if isinstance(value, BundleStatus) else BundleStatus(str(value))

    ordinary = {
        answer: bundle for answer, bundle in bundles.items()
        if answer not in special_candidate_ids
        and status_of(bundle) in {BundleStatus.FULL, BundleStatus.PARTIAL}
    }
    if ordinary:
        full = {answer: bundle for answer, bundle in ordinary.items() if status_of(bundle) is BundleStatus.FULL}
        pool = full or ordinary
        tied = sorted(pool)
        if len(tied) == 1:
            return CCEADecision(DecisionStatus.RESOLVED_BY_EVIDENCE, tied[0], DecisionStatus.RESOLVED_BY_EVIDENCE)
        return CCEADecision(
            DecisionStatus.UNRESOLVED, None, DecisionStatus.UNRESOLVED,
            tied_answers=tied, diagnostics={"needs_contrastive": True},
        )
    valid_special = sorted(
        answer for answer in special_candidate_ids
        if answer in bundles and status_of(bundles[answer]) is BundleStatus.FULL
    )
    if len(valid_special) == 1:
        return CCEADecision(DecisionStatus.RESOLVED_BY_SPECIAL_RULE, valid_special[0], DecisionStatus.RESOLVED_BY_SPECIAL_RULE)
    remaining = sorted(
        answer for answer in proposed_answers
        if answer in bundles and status_of(bundles[answer]) is not BundleStatus.INVALID
    )
    tied = remaining or sorted(proposed_answers)
    return CCEADecision(DecisionStatus.UNRESOLVED, None, DecisionStatus.UNRESOLVED, tied_answers=tied)


def run_contrastive_tie(decision: CCEADecision, payload: Dict[str, Any]) -> CCEADecision:
    winner = str(payload.get("winner") or "").strip()
    if winner in decision.tied_answers:
        return CCEADecision(DecisionStatus.RESOLVED_BY_CONTRASTIVE, winner, DecisionStatus.RESOLVED_BY_CONTRASTIVE)
    return CCEADecision(DecisionStatus.UNRESOLVED, None, DecisionStatus.UNRESOLVED, tied_answers=decision.tied_answers)


def run_forced_choice(decision: CCEADecision, payload: Dict[str, Any]) -> CCEADecision:
    winner = str(payload.get("winner") or "").strip()
    if decision.status is DecisionStatus.UNRESOLVED and winner in decision.tied_answers:
        decision.status = DecisionStatus.RESOLVED_BY_FORCED_CHOICE
        decision.final_answer = winner
        decision.evidence_status = DecisionStatus.UNRESOLVED
        decision.forced_choice_used = True
        decision.diagnostics["forced_choice"] = {
            "winner": winner,
            "reason": str(payload.get("reason") or ""),
        }
    return decision
