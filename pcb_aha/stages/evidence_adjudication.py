from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

from ..contracts import (
    AnswerBundle, AtomicObservation, BundleStatus,
    CCEADecision, ClauseLogic, ClauseStatus,
    DecisionStatus, EvidenceArgument, ObservationStatus, OptionClause,
    QueryPolarity, QuestionSemantics,
)


def _tokens(text: str) -> Set[str]:
    aliases = {"pins": "pin", "visible": "", "component": "", "the": "", "is": "", "are": ""}
    return {aliases.get(token, token) for token in re.findall(r"[a-z0-9]+", text.lower()) if aliases.get(token, token)}


def _same_fact(left: str, right: str) -> bool:
    a, b = _tokens(left), _tokens(right)
    if not a or not b:
        return left.strip().lower() == right.strip().lower()
    return a <= b or b <= a or len(a & b) / len(a | b) >= 0.65


def normalize_atomic_observations(candidate_cards: Mapping[str, Any]) -> List[AtomicObservation]:
    atomic: List[AtomicObservation] = []
    for source, card in candidate_cards.items():
        observations = card.observations if hasattr(card, "observations") else card.get("observations", [])
        for value in observations:
            text = str(value.get("text") or "") if isinstance(value, dict) else str(value or "")
            if not text.strip():
                continue
            existing = next((row for row in atomic if _same_fact(row.text, text)), None)
            if existing:
                if source not in existing.proposed_by:
                    existing.proposed_by.append(source)
                continue
            dimension = str(value.get("dimension") or value.get("type") or "other") if isinstance(value, dict) else "other"
            atomic.append(AtomicObservation(f"AO{len(atomic)+1}", text.strip(), dimension, [source]))
    return atomic


def verify_atomic_observations(
    observations: Iterable[AtomicObservation], verification_payload: Dict[str, Any]
) -> List[AtomicObservation]:
    rows = verification_payload.get("verification", []) if isinstance(verification_payload, dict) else []
    by_id = {str(row.get("id")): row for row in rows if isinstance(row, dict)}
    output = []
    for observation in observations:
        raw = by_id.get(observation.observation_id, {})
        try:
            status = ObservationStatus(str(raw.get("status") or "UNKNOWN").upper())
        except ValueError:
            status = ObservationStatus.UNKNOWN
        observation.status = status
        observation.visible_evidence = str(raw.get("visible_evidence") or "")
        output.append(observation)
    return output


def align_evidence_to_candidates(
    payload: Dict[str, Any], *, clauses: Mapping[str, List[OptionClause]],
    verified_observation_ids: Set[str], argument_prefix: str = "ARG",
) -> Dict[str, Any]:
    if not isinstance(payload.get("arguments"), list) or not isinstance(payload.get("alignments"), dict):
        raise ValueError("alignment payload requires top-level arguments and alignments")
    try:
        query_mode = QueryPolarity(str(payload.get("query_mode") or "").upper())
    except ValueError as exc:
        raise ValueError("alignment payload requires valid query_mode") from exc
    clause_ids = {answer: {row.clause_id for row in rows} for answer, rows in clauses.items()}
    arguments: List[EvidenceArgument] = []
    raw_to_id: Dict[str, str] = {}
    seen_paths = set()
    for raw in payload["arguments"]:
        if not isinstance(raw, dict):
            continue
        answer = str(raw.get("answer") or "").strip()
        clause_id = str(raw.get("clause_id") or "")
        obs_ids = [str(item) for item in raw.get("observation_ids", []) if str(item) in verified_observation_ids]
        dimension = str(raw.get("dimension") or "other")
        path = (answer, clause_id, dimension)
        if answer not in clauses or clause_id not in clause_ids.get(answer, set()) or not obs_ids or path in seen_paths:
            continue
        seen_paths.add(path)
        normalized_id = f"{argument_prefix}{len(arguments)+1}"
        raw_to_id[str(raw.get("id") or normalized_id)] = normalized_id
        arguments.append(EvidenceArgument(normalized_id, obs_ids, dimension, answer, clause_id, str(raw.get("short_claim") or raw.get("visual_claim") or "")))
    valid_argument_ids = {row.argument_id for row in arguments}
    alignments: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for answer, option_clauses in clauses.items():
        raw_answer = payload["alignments"].get(answer, {})
        alignments[answer] = {}
        for clause in option_clauses:
            raw = raw_answer.get(clause.clause_id, {}) if isinstance(raw_answer, dict) else {}
            refs = [raw_to_id.get(str(item), str(item)) for item in raw.get("argument_ids", [])]
            refs = list(dict.fromkeys(item for item in refs if item in valid_argument_ids))[:2]
            try:
                status = ClauseStatus(str(raw.get("status") or "NEI").upper())
            except ValueError:
                status = ClauseStatus.NEI
            if status is not ClauseStatus.NEI and not refs:
                status = ClauseStatus.NEI
            alignments[answer][clause.clause_id] = {"status": status.value, "argument_ids": refs}
    return {
        "query_mode": query_mode,
        "query_mode_reason": str(payload.get("query_mode_reason") or ""),
        "arguments": arguments,
        "alignments": alignments,
        "audit_changed": bool(payload.get("audit_changed")),
        "audit_reason": str(payload.get("audit_reason") or ""),
    }


def _proposition_status(
    option_clauses: List[OptionClause],
    alignments: Mapping[str, Mapping[str, Dict[str, Any]]],
    answer: str,
) -> ClauseStatus:
    statuses = {
        clause.clause_id: ClauseStatus(
            str(alignments.get(answer, {}).get(clause.clause_id, {}).get("status") or "NEI")
        )
        for clause in option_clauses
    }
    required = [row for row in option_clauses if row.logic is ClauseLogic.AND_REQUIRED]
    alternatives = [row for row in option_clauses if row.logic is ClauseLogic.OR_ALTERNATIVE]
    if any(statuses[row.clause_id] is ClauseStatus.REFUTES for row in required):
        return ClauseStatus.REFUTES
    if alternatives and all(
        statuses[row.clause_id] is ClauseStatus.REFUTES for row in alternatives
    ):
        return ClauseStatus.REFUTES
    required_supported = all(
        statuses[row.clause_id] is ClauseStatus.SUPPORTS for row in required
    )
    alternatives_supported = not alternatives or any(
        statuses[row.clause_id] is ClauseStatus.SUPPORTS for row in alternatives
    )
    if option_clauses and required_supported and alternatives_supported:
        return ClauseStatus.SUPPORTS
    return ClauseStatus.NEI


def build_answer_bundles(
    proposed_answers: Set[str],
    clauses: Mapping[str, List[OptionClause]],
    alignments: Mapping[str, Mapping[str, Dict[str, Any]]],
    *, semantics: Optional[QuestionSemantics] = None,
) -> Dict[str, AnswerBundle]:
    bundles: Dict[str, AnswerBundle] = {}
    semantics = semantics or QuestionSemantics(QueryPolarity.SELECT_TRUE, "default_select_true")
    for answer in proposed_answers:
        option_clauses = clauses.get(answer, [])
        supported, refuted, unknown, argument_ids = [], [], [], []
        for clause in option_clauses:
            raw = alignments.get(answer, {}).get(clause.clause_id, {})
            status = ClauseStatus(str(raw.get("status") or "NEI"))
            if status is ClauseStatus.SUPPORTS:
                supported.append(clause.clause_id)
                argument_ids.extend(str(item) for item in raw.get("argument_ids", []))
            elif status is ClauseStatus.REFUTES:
                refuted.append(clause.clause_id)
            else:
                unknown.append(clause.clause_id)
        proposition_status = _proposition_status(option_clauses, alignments, answer)
        if semantics.polarity is QueryPolarity.SELECT_TRUE:
            if proposition_status is ClauseStatus.REFUTES:
                status = BundleStatus.INVALID
            elif proposition_status is ClauseStatus.SUPPORTS:
                status = BundleStatus.FULL
            elif supported:
                status = BundleStatus.PARTIAL
            else:
                status = BundleStatus.INVALID
        else:
            if proposition_status is ClauseStatus.REFUTES:
                status = BundleStatus.FULL
                argument_ids.extend(
                    str(item)
                    for clause in option_clauses
                    if clause.clause_id in refuted
                    for item in alignments.get(answer, {}).get(clause.clause_id, {}).get("argument_ids", [])
                )
            elif proposition_status is ClauseStatus.SUPPORTS:
                status = BundleStatus.INVALID
            elif refuted:
                status = BundleStatus.PARTIAL
            else:
                status = BundleStatus.INVALID
        bundles[answer] = AnswerBundle(answer, status, supported, refuted, unknown, list(dict.fromkeys(argument_ids)))
    return bundles


def select_by_evidence(
    bundles: Mapping[str, Any], *, proposed_answers: Set[str],
    special_candidate_ids: Set[str] | None = None,
) -> CCEADecision:
    special_candidate_ids = set(special_candidate_ids or ())
    def status_of(bundle: Any) -> BundleStatus:
        value = bundle.status if hasattr(bundle, "status") else bundle.get("status")
        return value if isinstance(value, BundleStatus) else BundleStatus(str(value))
    def arguments_of(bundle: Any) -> List[str]:
        return list(bundle.argument_ids if hasattr(bundle, "argument_ids") else bundle.get("argument_ids", []))
    ordinary = {
        answer: bundle for answer, bundle in bundles.items()
        if answer not in special_candidate_ids
        and status_of(bundle) in {BundleStatus.FULL, BundleStatus.PARTIAL}
    }
    if ordinary:
        full = {answer: bundle for answer, bundle in ordinary.items() if status_of(bundle) is BundleStatus.FULL}
        pool = full or ordinary
        max_args = max(len(arguments_of(bundle)) for bundle in pool.values())
        tied = [answer for answer, bundle in pool.items() if len(arguments_of(bundle)) == max_args]
        if len(tied) == 1:
            return CCEADecision(
                DecisionStatus.RESOLVED_BY_EVIDENCE, tied[0],
                DecisionStatus.RESOLVED_BY_EVIDENCE,
            )
        return CCEADecision(
            DecisionStatus.UNRESOLVED, None, DecisionStatus.UNRESOLVED,
            tied_answers=sorted(tied), diagnostics={"needs_contrastive": True},
        )
    valid_special = sorted(
        answer for answer in special_candidate_ids
        if answer in bundles and status_of(bundles[answer]) is BundleStatus.FULL
    )
    if len(valid_special) == 1:
        return CCEADecision(
            DecisionStatus.RESOLVED_BY_SPECIAL_RULE, valid_special[0],
            DecisionStatus.RESOLVED_BY_SPECIAL_RULE,
        )
    return CCEADecision(
        DecisionStatus.UNRESOLVED, None, DecisionStatus.UNRESOLVED,
        tied_answers=sorted(proposed_answers - special_candidate_ids),
    )


def run_contrastive_tie(decision: CCEADecision, payload: Dict[str, Any]) -> CCEADecision:
    winner = str(payload.get("winner") or "").strip()
    if winner in decision.tied_answers:
        return CCEADecision(
            DecisionStatus.RESOLVED_BY_CONTRASTIVE, winner,
            DecisionStatus.RESOLVED_BY_CONTRASTIVE,
        )
    return CCEADecision(
        DecisionStatus.UNRESOLVED, None, DecisionStatus.UNRESOLVED,
        tied_answers=decision.tied_answers,
    )


def run_forced_choice(decision: CCEADecision, payload: Dict[str, Any]) -> CCEADecision:
    winner = str(payload.get("winner") or "").strip()
    if decision.status is DecisionStatus.UNRESOLVED and winner in decision.tied_answers:
        decision.status = DecisionStatus.RESOLVED_BY_FORCED_CHOICE
        decision.final_answer = winner
        decision.evidence_status = DecisionStatus.UNRESOLVED
        decision.forced_choice_used = True
        decision.diagnostics["forced_choice"] = {
            "winner": winner,
            "observation": str(payload.get("observation") or ""),
            "reason": str(payload.get("reason") or ""),
        }
    return decision
