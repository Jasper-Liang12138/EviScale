from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from pcb_aha import prompts
from pcb_aha.config import AHAConfig
from pcb_aha.contracts import (
    AnswerBundle,
    AtomicObservation,
    BundleStatus,
    CCEADecision,
    ClauseLogic,
    ClauseStatus,
    DecisionStatus,
    ObservationStatus,
    OptionClause,
    ProblemInstance,
    QueryPolarity,
    QuestionSemantics,
    SkillUse,
    SourceHypothesis,
)
from pcb_aha.evidence_adjudication import (
    _proposition_status,
    align_evidence_to_answers,
    build_answer_bundles,
    run_contrastive_tie,
    run_forced_choice,
    select_by_evidence,
)
from pcb_aha.vlm_client import JsonResponseError

from .evidence_views import assert_private_view_integrity, private_evidence_views
from .metrics import AblationCase, CandidateVerdict


SOURCE_NAMES = ("baseline", "raw", "skill")
NON_E_ANSWERS = ("A", "B", "C", "D")
STATUS_RANK = {
    BundleStatus.INVALID: 0,
    BundleStatus.PARTIAL: 1,
    BundleStatus.FULL: 2,
}


@dataclass(frozen=True)
class FrozenTraceRow:
    sample_id: str
    gold_answer: str
    hypotheses: Dict[str, SourceHypothesis]
    verified_observations: Tuple[AtomicObservation, ...]
    clauses: Dict[str, List[OptionClause]]
    query_mode: QueryPolarity
    raw: Mapping[str, Any]


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hypotheses_digest(rows: Iterable[Mapping[str, Any]]) -> str:
    payload = [
        {
            "sample_id": str(row.get("sample_id") or ""),
            "hypotheses": row.get("hypotheses"),
        }
        for row in rows
    ]
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _field(row: Any, name: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(name, default)
    return getattr(row, name, default)


def _evaluation_manifest_samples(manifest_samples: Iterable[Any]) -> List[Any]:
    return [
        sample
        for sample in manifest_samples
        if _field(sample, "split") in {"val", "test"}
        and _field(sample, "task", "task2") == "task2"
        and _field(sample, "question_type", "choice") == "choice"
    ]


def validate_source_trace(
    trace_rows: Iterable[Mapping[str, Any]],
    manifest_samples: Iterable[Any],
    expected_trace_sha256: Optional[str],
    actual_trace_sha256: str,
    *,
    limit: Optional[int] = 100,
) -> List[Mapping[str, Any]]:
    rows = list(trace_rows)
    if expected_trace_sha256 and expected_trace_sha256 != actual_trace_sha256:
        raise ValueError(
            "source trace SHA mismatch: "
            f"expected {expected_trace_sha256}, got {actual_trace_sha256}"
        )

    sample_ids = [str(row.get("sample_id") or "") for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("source trace has duplicate sample IDs")

    manifest_rows = _evaluation_manifest_samples(manifest_samples)
    expected_count = len(manifest_rows) if limit is None else limit
    if len(rows) != expected_count:
        raise ValueError(
            f"source trace count mismatch: expected {expected_count}, got {len(rows)}"
        )
    expected_ids = [
        str(_field(sample, "sample_id") or "")
        for sample in manifest_rows[:expected_count]
    ]
    if sample_ids != expected_ids:
        raise ValueError(
            "source trace order mismatch for manifest val/test samples: "
            f"expected {expected_ids}, got {sample_ids}"
        )

    for row in rows:
        sample_id = str(row.get("sample_id") or "")
        hypotheses = row.get("hypotheses")
        if not isinstance(hypotheses, Mapping):
            raise ValueError(f"hypotheses missing for {sample_id}")
        missing = [source for source in SOURCE_NAMES if source not in hypotheses]
        if missing:
            raise ValueError(
                f"hypotheses keys missing for {sample_id}: {', '.join(missing)}"
            )
        for source in ("baseline", "raw"):
            card = hypotheses.get(source)
            answer = card.get("locked_answer") if isinstance(card, Mapping) else None
            if not str(answer or "").strip():
                raise ValueError(
                    f"locked_answer missing for {sample_id} {source} hypothesis"
                )
        skill = hypotheses.get("skill")
        if not isinstance(skill, Mapping):
            raise ValueError(f"hypotheses skill payload invalid for {sample_id}")
        skill_answer = skill.get("locked_answer")
        if not str(skill_answer or "").strip() and not bool(skill.get("abstain")):
            raise ValueError(
                f"skill abstention invalid for {sample_id}: null locked_answer "
                "requires abstain=true"
            )
    return rows


def _parse_skill_use(payload: Mapping[str, Any]) -> SkillUse:
    return SkillUse(
        skill_id=str(payload.get("skill_id") or ""),
        observed_fields=[str(item) for item in payload.get("observed_fields", [])],
        operation_result=str(payload.get("operation_result") or ""),
        intermediate_concept=str(payload.get("intermediate_concept") or ""),
        mapped_option=str(payload.get("mapped_option") or ""),
    )


def _parse_hypothesis(source: str, payload: Mapping[str, Any]) -> SourceHypothesis:
    return SourceHypothesis(
        source=source,
        locked_answer=payload.get("locked_answer"),
        observations=list(payload.get("observations", [])),
        claims=list(payload.get("claims", [])),
        reason=str(payload.get("reason") or ""),
        provenance=dict(payload.get("provenance", {})),
        skill_ids=[str(item) for item in payload.get("skill_ids", [])],
        skill_uses=[
            _parse_skill_use(item)
            for item in payload.get("skill_uses", [])
            if isinstance(item, Mapping)
        ],
        positive_ruleout_links=[
            str(item) for item in payload.get("positive_ruleout_links", [])
        ],
        abstain=bool(payload.get("abstain")),
        diagnostics=[str(item) for item in payload.get("diagnostics", [])],
    )


def _parse_observation(payload: Mapping[str, Any]) -> AtomicObservation:
    return AtomicObservation(
        observation_id=str(
            payload.get("observation_id") or payload.get("id") or ""
        ),
        text=str(payload.get("text") or ""),
        dimension=str(payload.get("dimension") or ""),
        proposed_by=[str(item) for item in payload.get("proposed_by", [])],
        status=ObservationStatus(str(payload.get("status") or "UNKNOWN").upper()),
        visible_evidence=str(payload.get("visible_evidence") or ""),
    )


def _parse_clause(payload: Mapping[str, Any], answer: str) -> OptionClause:
    return OptionClause(
        clause_id=str(payload.get("clause_id") or payload.get("id") or ""),
        answer=str(payload.get("answer") or answer),
        text=str(payload.get("text") or ""),
        logic=ClauseLogic(str(payload.get("logic") or "AND_REQUIRED").upper()),
    )


def parse_frozen_trace_row(row: Mapping[str, Any]) -> FrozenTraceRow:
    hypotheses_payload = row.get("hypotheses")
    if not isinstance(hypotheses_payload, Mapping):
        raise ValueError("source trace row requires hypotheses")
    adjudication = row.get("adjudication")
    if not isinstance(adjudication, Mapping):
        raise ValueError("source trace row requires adjudication")
    observations_payload = adjudication.get("verified_observations")
    clauses_payload = adjudication.get("clauses")
    if not isinstance(observations_payload, list):
        raise ValueError("source trace row requires verified_observations")
    if not isinstance(clauses_payload, Mapping):
        raise ValueError("source trace row requires clauses")
    final_alignment = adjudication.get("final_alignment")
    if not isinstance(final_alignment, Mapping):
        final_alignment = {}
    raw_query_mode = adjudication.get("query_mode") or final_alignment.get("query_mode")
    query_mode = QueryPolarity(str(raw_query_mode or "").upper())
    hypotheses = {
        str(source): _parse_hypothesis(str(source), payload)
        for source, payload in hypotheses_payload.items()
        if isinstance(payload, Mapping)
    }
    observations = tuple(
        _parse_observation(payload)
        for payload in observations_payload
        if isinstance(payload, Mapping)
    )
    parsed_clauses = {
        str(answer): [
            _parse_clause(payload, str(answer))
            for payload in option_clauses
            if isinstance(payload, Mapping)
        ]
        for answer, option_clauses in clauses_payload.items()
        if isinstance(option_clauses, list)
    }
    return FrozenTraceRow(
        sample_id=str(row.get("sample_id") or ""),
        gold_answer=str(row.get("gold_answer") or ""),
        hypotheses=hypotheses,
        verified_observations=observations,
        clauses=parsed_clauses,
        query_mode=query_mode,
        raw=row,
    )


def _active_candidates(
    hypotheses: Mapping[str, SourceHypothesis],
) -> Tuple[Tuple[str, str], ...]:
    return tuple(
        (source, str(card.locked_answer))
        for source, card in hypotheses.items()
        if card.locked_answer and not card.abstain
    )


def _answer_bundle(payload: Mapping[str, Any], answer: str) -> AnswerBundle:
    return AnswerBundle(
        answer=answer,
        status=BundleStatus(str(payload.get("status") or "INVALID")),
        supported_clause_ids=[
            str(item) for item in payload.get("supported_clause_ids", [])
        ],
        refuted_clause_ids=[
            str(item) for item in payload.get("refuted_clause_ids", [])
        ],
        unknown_clause_ids=[
            str(item) for item in payload.get("unknown_clause_ids", [])
        ],
        argument_ids=[str(item) for item in payload.get("argument_ids", [])],
        e_gate_valid=bool(payload.get("e_gate_valid")),
    )


def _alignment_rows(parsed: FrozenTraceRow) -> Mapping[str, Mapping[str, Any]]:
    adjudication = parsed.raw.get("adjudication", {})
    final_alignment = adjudication.get("final_alignment", {})
    alignments = final_alignment.get("alignments", {})
    return alignments if isinstance(alignments, Mapping) else {}


def _e_explicit_disproof(
    query_mode: QueryPolarity,
    clauses: Mapping[str, List[OptionClause]],
    alignments: Mapping[str, Mapping[str, Any]],
) -> bool:
    disproof_status = (
        ClauseStatus.SUPPORTS
        if query_mode is QueryPolarity.SELECT_TRUE
        else ClauseStatus.REFUTES
    )
    return any(
        _proposition_status(clauses.get(answer, []), alignments, answer)
        is disproof_status
        for answer in NON_E_ANSWERS
    )


def _verdict(
    source: str,
    answer: str,
    bundle: AnswerBundle,
    query_mode: QueryPolarity,
    clauses: Mapping[str, List[OptionClause]],
    alignments: Mapping[str, Mapping[str, Any]],
) -> CandidateVerdict:
    if answer == "E":
        return CandidateVerdict(
            source=source,
            answer=answer,
            bundle_status=bundle.status,
            proposition_status=None,
            e_gate_valid=bundle.e_gate_valid,
            e_gate_explicit_disproof=(
                not bundle.e_gate_valid
                and _e_explicit_disproof(query_mode, clauses, alignments)
            ),
        )
    return CandidateVerdict(
        source=source,
        answer=answer,
        bundle_status=bundle.status,
        proposition_status=_proposition_status(
            clauses.get(answer, []), alignments, answer
        ),
    )


def shared_case_from_trace(row: Mapping[str, Any]) -> AblationCase:
    parsed = parse_frozen_trace_row(row)
    adjudication = row.get("adjudication", {})
    bundles_payload = adjudication.get("bundles", {})
    if not isinstance(bundles_payload, Mapping):
        raise ValueError("source trace row requires frozen bundles")
    alignments = _alignment_rows(parsed)
    candidates = _active_candidates(parsed.hypotheses)
    verdicts = []
    for source, answer in candidates:
        bundle_payload = bundles_payload.get(answer)
        if not isinstance(bundle_payload, Mapping):
            raise ValueError(
                f"source trace row missing frozen bundle for answer {answer}"
            )
        bundle = _answer_bundle(bundle_payload, answer)
        verdicts.append(_verdict(
            source,
            answer,
            bundle,
            parsed.query_mode,
            parsed.clauses,
            alignments,
        ))

    decision_payload = row.get("decision", {})
    status = DecisionStatus(str(decision_payload.get("status") or "UNRESOLVED"))
    final_answer = decision_payload.get("final_answer")
    diagnostics = adjudication.get("diagnostics", {})
    infrastructure_failure = bool(
        diagnostics.get("infrastructure_failure")
        if isinstance(diagnostics, Mapping)
        else False
    )
    unresolved = (
        status is DecisionStatus.UNRESOLVED
        or final_answer is None
    )
    return AblationCase(
        sample_id=parsed.sample_id,
        gold_answer=parsed.gold_answer,
        final_answer=None if unresolved else str(final_answer),
        query_mode=parsed.query_mode,
        candidate_answers=candidates,
        candidate_verdicts=tuple(verdicts),
        unresolved=unresolved,
        infrastructure_failure=infrastructure_failure,
    )


def merge_lane_bundles(
    lane_bundles: Iterable[Tuple[str, AnswerBundle]],
) -> Dict[str, AnswerBundle]:
    grouped: Dict[str, List[AnswerBundle]] = {}
    for _source, bundle in lane_bundles:
        grouped.setdefault(bundle.answer, []).append(bundle)

    merged: Dict[str, AnswerBundle] = {}
    for answer, bundles in grouped.items():
        best_rank = max(STATUS_RANK[bundle.status] for bundle in bundles)
        best_status = [
            bundle for bundle in bundles
            if STATUS_RANK[bundle.status] == best_rank
        ]
        selected = max(best_status, key=lambda bundle: len(bundle.argument_ids))
        merged[answer] = AnswerBundle(
            answer=answer,
            status=selected.status,
            supported_clause_ids=list(selected.supported_clause_ids),
            refuted_clause_ids=list(selected.refuted_clause_ids),
            unknown_clause_ids=list(selected.unknown_clause_ids),
            argument_ids=list(selected.argument_ids),
            e_gate_valid=selected.e_gate_valid,
        )
    return merged


def _alignment_prompt_payload(aligned: Mapping[str, Any]) -> Dict[str, Any]:
    query_mode = aligned.get("query_mode")
    return {
        "query_mode": (
            query_mode.value if isinstance(query_mode, QueryPolarity) else query_mode
        ),
        "query_mode_reason": str(aligned.get("query_mode_reason") or ""),
        "arguments": [asdict(row) for row in aligned.get("arguments", [])],
        "alignments": aligned.get("alignments", {}),
    }


def _alignment_content_payload(aligned: Mapping[str, Any]) -> Dict[str, Any]:
    payload = _alignment_prompt_payload(aligned)
    payload.pop("query_mode_reason", None)
    return payload


def _alignment_trace_payload(aligned: Mapping[str, Any]) -> Dict[str, Any]:
    payload = _alignment_prompt_payload(aligned)
    payload["audit_changed"] = bool(aligned.get("audit_changed"))
    payload["audit_reason"] = str(aligned.get("audit_reason") or "")
    return payload


def _empty_alignment(
    query_mode: QueryPolarity,
    clauses: Mapping[str, List[OptionClause]],
) -> Dict[str, Any]:
    return {
        "query_mode": query_mode,
        "query_mode_reason": "frozen_source_trace",
        "arguments": [],
        "alignments": {
            answer: {
                clause.clause_id: {"status": "NEI", "argument_ids": []}
                for clause in option_clauses
            }
            for answer, option_clauses in clauses.items()
        },
        "audit_changed": False,
        "audit_reason": "",
    }


def _response_diagnostics(response: Any) -> Dict[str, Any]:
    return {
        "retried": bool(getattr(response, "retried", False)),
        "finish_reason": getattr(response, "finish_reason", None),
        "diagnostics": _jsonable(getattr(response, "diagnostics", {})),
    }


def run_private_adjudication(
    client: Any,
    sample: ProblemInstance,
    row: Mapping[str, Any],
    config: AHAConfig,
    source_trace_digest: str,
) -> Tuple[CCEADecision, Dict[str, Any], AblationCase]:
    parsed = parse_frozen_trace_row(row)
    candidates = _active_candidates(parsed.hypotheses)
    proposed_answers = {answer for _, answer in candidates}
    views = private_evidence_views(
        parsed.hypotheses,
        parsed.verified_observations,
        source_trace_digest,
    )
    assert_private_view_integrity(views, parsed.verified_observations)
    views_by_source = {view.source: view for view in views}
    global_disagreement = len(proposed_answers) >= 2
    semantics = QuestionSemantics(parsed.query_mode, "frozen_source_trace")
    lane_traces = []
    lane_bundles: List[Tuple[str, AnswerBundle]] = []
    verdicts = []
    primary_failures = 0
    audit_failures = 0

    for source, answer in candidates:
        view = views_by_source[source]
        evidence = list(view.evidence_rows)
        diagnostics: Dict[str, Any] = {
            "primary_alignment_parse_failure_count": 0,
            "alignment_audit_used": global_disagreement,
            "alignment_audit_changed": False,
            "alignment_audit_parse_failure_count": 0,
            "model_reported_query_mode": None,
            "audit_model_reported_query_mode": None,
            "query_mode_mismatch": False,
        }
        primary = _empty_alignment(parsed.query_mode, parsed.clauses)
        audit: Optional[Dict[str, Any]] = None
        final = primary
        try:
            alignment_response = client.json(
                prompt=prompts.alignment(
                    sample.question,
                    sample.options,
                    proposed_answers,
                    parsed.clauses,
                    evidence,
                ),
                repair_prompt=prompts.alignment(
                    sample.question,
                    sample.options,
                    proposed_answers,
                    parsed.clauses,
                    evidence,
                    compact=True,
                ),
                system=prompts.SYSTEM_CCEA,
                image_paths=[sample.image_path],
                max_tokens=config.token_budgets.alignment,
                required_keys={"query_mode", "arguments", "alignments"},
            )
            diagnostics["primary_call"] = _response_diagnostics(
                alignment_response
            )
            primary = align_evidence_to_answers(
                alignment_response.payload,
                clauses=parsed.clauses,
                verified_observation_ids=set(view.evidence_ids),
                argument_prefix="ARG",
            )
            reported_mode = primary["query_mode"]
            diagnostics["model_reported_query_mode"] = reported_mode.value
            diagnostics["query_mode_mismatch"] = reported_mode is not parsed.query_mode
            primary["query_mode"] = parsed.query_mode
            final = primary
        except (JsonResponseError, ValueError) as exc:
            primary_failures += 1
            diagnostics["primary_alignment_parse_failure_count"] = 1
            diagnostics["primary_alignment_error"] = str(exc)

        if global_disagreement and not diagnostics[
            "primary_alignment_parse_failure_count"
        ]:
            try:
                audit_prompt = prompts.alignment_audit(
                    sample.question,
                    sample.options,
                    proposed_answers,
                    parsed.clauses,
                    evidence,
                    _alignment_prompt_payload(primary),
                )
                audit_response = client.json(
                    prompt=audit_prompt,
                    repair_prompt=prompts.compact_retry(audit_prompt),
                    system=prompts.SYSTEM_CCEA,
                    image_paths=[sample.image_path],
                    max_tokens=config.token_budgets.alignment,
                    required_keys={
                        "query_mode",
                        "arguments",
                        "alignments",
                        "audit_changed",
                        "audit_reason",
                    },
                )
                diagnostics["audit_call"] = _response_diagnostics(audit_response)
                audit = align_evidence_to_answers(
                    audit_response.payload,
                    clauses=parsed.clauses,
                    verified_observation_ids=set(view.evidence_ids),
                    argument_prefix="AUDIT_ARG",
                )
                audit_reported_mode = audit["query_mode"]
                diagnostics[
                    "audit_model_reported_query_mode"
                ] = audit_reported_mode.value
                diagnostics["query_mode_mismatch"] = bool(
                    diagnostics["query_mode_mismatch"]
                    or audit_reported_mode is not parsed.query_mode
                )
                audit["query_mode"] = parsed.query_mode
                diagnostics["alignment_audit_changed"] = (
                    _alignment_content_payload(audit)
                    != _alignment_content_payload(primary)
                )
                final = audit
            except (JsonResponseError, ValueError) as exc:
                audit_failures += 1
                diagnostics["alignment_audit_parse_failure_count"] = 1
                diagnostics["alignment_audit_error"] = str(exc)

        all_bundles = build_answer_bundles(
            proposed_answers,
            parsed.clauses,
            final["alignments"],
            semantics=semantics,
        )
        retained = all_bundles[answer]
        lane_bundles.append((source, retained))
        verdict = _verdict(
            source,
            answer,
            retained,
            parsed.query_mode,
            parsed.clauses,
            final["alignments"],
        )
        verdicts.append(verdict)
        lane_traces.append({
            "source": source,
            "locked_answer": answer,
            "private_evidence_ids": list(view.evidence_ids),
            "primary_alignment": _jsonable(_alignment_trace_payload(primary)),
            "alignment_audit": (
                _jsonable(_alignment_trace_payload(audit))
                if audit is not None else None
            ),
            "final_alignment": _jsonable(_alignment_trace_payload(final)),
            "retained_bundle": _jsonable(asdict(retained)),
            "proposition_status": (
                verdict.proposition_status.value
                if verdict.proposition_status is not None else None
            ),
            "e_gate_valid": verdict.e_gate_valid,
            "e_gate_explicit_disproof": verdict.e_gate_explicit_disproof,
            "diagnostics": _jsonable(diagnostics),
        })

    merged = merge_lane_bundles(lane_bundles)
    diagnostics = {
        "primary_alignment_parse_failure_count": primary_failures,
        "alignment_audit_parse_failure_count": audit_failures,
        "contrastive_parse_failure_count": 0,
        "forced_choice_parse_failure_count": 0,
        "infrastructure_failure": bool(primary_failures),
    }
    contrastive_payload = None
    forced_payload = None
    if primary_failures:
        decision = CCEADecision(
            DecisionStatus.UNRESOLVED,
            None,
            DecisionStatus.UNRESOLVED,
            tied_answers=sorted(set(proposed_answers) & set(NON_E_ANSWERS)),
        )
    else:
        decision = select_by_evidence(
            merged,
            proposed_answers=proposed_answers,
        )

    if decision.status is DecisionStatus.UNRESOLVED and len(
        decision.tied_answers
    ) > 1:
        try:
            contrastive_prompt = prompts.contrastive(
                sample.question,
                sample.options,
                decision.tied_answers,
                parsed.clauses,
                forced=False,
            )
            contrastive_response = client.json(
                prompt=contrastive_prompt,
                repair_prompt=prompts.compact_retry(contrastive_prompt),
                system=prompts.SYSTEM_CCEA,
                image_paths=[sample.image_path],
                max_tokens=config.token_budgets.contrastive,
                required_keys={"winner", "verification"},
            )
            diagnostics["contrastive_call"] = _response_diagnostics(
                contrastive_response
            )
            contrastive_payload = contrastive_response.payload
            decision = run_contrastive_tie(decision, contrastive_payload)
        except (JsonResponseError, ValueError) as exc:
            diagnostics["contrastive_parse_failure_count"] = 1
            diagnostics["contrastive_error"] = str(exc)

    if (
        decision.status is DecisionStatus.UNRESOLVED
        and decision.tied_answers
        and not primary_failures
    ):
        try:
            forced_prompt = prompts.forced_choice(
                sample.question,
                sample.options,
                decision.tied_answers,
                parsed.clauses,
                [],
                {},
                merged,
            )
            forced_response = client.json(
                prompt=forced_prompt,
                repair_prompt=prompts.compact_retry(forced_prompt),
                system=prompts.SYSTEM_CCEA,
                image_paths=[sample.image_path],
                max_tokens=config.token_budgets.contrastive,
                required_keys={"winner", "observation", "reason"},
            )
            diagnostics["forced_choice_call"] = _response_diagnostics(
                forced_response
            )
            forced_payload = forced_response.payload
            decision = run_forced_choice(decision, forced_payload)
            if decision.status is DecisionStatus.UNRESOLVED:
                diagnostics["forced_choice_parse_failure_count"] = 1
                diagnostics["forced_choice_error"] = (
                    "winner outside tied answers"
                )
                diagnostics["infrastructure_failure"] = True
        except (JsonResponseError, ValueError) as exc:
            diagnostics["forced_choice_parse_failure_count"] = 1
            diagnostics["forced_choice_error"] = str(exc)
            diagnostics["infrastructure_failure"] = True

    if diagnostics["infrastructure_failure"]:
        decision = CCEADecision(
            DecisionStatus.UNRESOLVED,
            None,
            DecisionStatus.UNRESOLVED,
            tied_answers=list(decision.tied_answers),
            diagnostics=dict(decision.diagnostics),
        )
    unresolved = (
        decision.status is DecisionStatus.UNRESOLVED
        or decision.final_answer is None
    )
    case = AblationCase(
        sample_id=parsed.sample_id,
        gold_answer=parsed.gold_answer,
        final_answer=None if unresolved else decision.final_answer,
        query_mode=parsed.query_mode,
        candidate_answers=candidates,
        candidate_verdicts=tuple(verdicts),
        unresolved=unresolved,
        infrastructure_failure=bool(diagnostics["infrastructure_failure"]),
    )
    trace = {
        "sample_id": parsed.sample_id,
        "source_trace_digest": source_trace_digest,
        "query_mode": parsed.query_mode.value,
        "lanes": lane_traces,
        "merged_bundles": _jsonable({
            answer: asdict(bundle) for answer, bundle in merged.items()
        }),
        "contrastive": _jsonable(contrastive_payload),
        "forced_choice": _jsonable(forced_payload),
        "decision": _jsonable(asdict(decision)),
        "call_diagnostics": _jsonable(diagnostics),
        "case": _jsonable(asdict(case)),
    }
    return decision, trace, case
