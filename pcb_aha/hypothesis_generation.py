from __future__ import annotations

from typing import Any, Dict, Iterable, List, Set

from .contracts import SourceHypothesis
from . import prompts


class SkillCandidateValidationError(ValueError):
    pass


def _skill_candidate_error(
    card: SourceHypothesis,
    admitted_skill_ids: Set[str],
    decision_skill_ids: Set[str],
) -> str | None:
    used_ids = {use.skill_id for use in card.skill_uses if use.skill_id}
    referenced_ids = set(card.skill_ids) | used_ids
    illegal_ids = referenced_ids - admitted_skill_ids
    if not admitted_skill_ids:
        return "no_admitted_skills"
    if illegal_ids:
        return "unadmitted_skill_reference"
    if card.locked_answer not in {"A", "B", "C", "D"}:
        return "skill_answer_must_be_a_to_d"
    if not card.skill_uses:
        return "missing_skill_uses"
    if any(not use.operation_result.strip() for use in card.skill_uses):
        return "missing_skill_operation_result"
    if any(use.mapped_option != card.locked_answer for use in card.skill_uses):
        return "skill_use_option_mismatch"
    decision_uses = [use for use in card.skill_uses if use.skill_id in decision_skill_ids]
    if not decision_uses:
        return "missing_decision_skill_use"
    if any(not use.intermediate_concept.strip() for use in decision_uses):
        return "missing_decision_intermediate_concept"
    return None


def enforce_skill_candidate(
    card: SourceHypothesis, *, admitted_skill_ids: Set[str],
    decision_skill_ids: Set[str] | None = None,
) -> SourceHypothesis:
    decision_ids = set(admitted_skill_ids if decision_skill_ids is None else decision_skill_ids)
    error = _skill_candidate_error(card, admitted_skill_ids, decision_ids)
    if error:
        card.locked_answer = None
        card.abstain = True
        card.diagnostics.append(error)
    return card


def generate_baseline_candidate(payload: Dict[str, Any]) -> SourceHypothesis:
    return SourceHypothesis.from_payload("baseline", payload)


def generate_raw_candidate(payload: Dict[str, Any], *, raw_transfer_used: bool) -> SourceHypothesis:
    card = SourceHypothesis.from_payload("raw", payload)
    card.provenance["raw_transfer_used"] = raw_transfer_used
    return card


def generate_skill_candidate(
    payload: Dict[str, Any], *, admitted_skill_ids: Iterable[str],
    decision_skill_ids: Iterable[str] | None = None,
) -> SourceHypothesis:
    admitted = set(admitted_skill_ids)
    decisions = admitted if decision_skill_ids is None else set(decision_skill_ids)
    return enforce_skill_candidate(
        SourceHypothesis.from_payload("skill", payload),
        admitted_skill_ids=admitted,
        decision_skill_ids=decisions,
    )


def request_baseline(client: Any, sample: Any, *, max_tokens: int) -> SourceHypothesis:
    prompt = prompts.baseline_candidate(sample.question, sample.options)
    response = client.json(prompt=prompt, system=prompts.SYSTEM_BASELINE, image_paths=[sample.image_path], max_tokens=max_tokens, required_keys={"answer", "observations", "claims"}, repair_prompt=prompts.compact_retry(prompt))
    return generate_baseline_candidate(response.payload)


def request_raw(client: Any, sample: Any, exemplar: Any, filtered_case: Any, *, max_tokens: int) -> SourceHypothesis:
    images = [sample.image_path] + ([exemplar.image_path] if exemplar is not None else [])
    prompt = prompts.raw_candidate(sample.question, sample.options, filtered_case)
    response = client.json(prompt=prompt, system=prompts.SYSTEM_RAW, image_paths=images, max_tokens=max_tokens, required_keys={"answer", "observations", "claims"}, repair_prompt=prompts.compact_retry(prompt))
    return generate_raw_candidate(response.payload, raw_transfer_used=filtered_case.raw_transfer_used)


def request_skill(client: Any, sample: Any, cards: List[Dict[str, Any]], audits: List[Any], *, max_tokens: int) -> SourceHypothesis:
    if not cards:
        raise ValueError("forced skill admission requires a non-empty Skill Bank")
    admitted_ids = [str(card.get("skill_id")) for card in cards]
    decision_ids = {
        str(card.get("skill_id"))
        for card in cards
        if str(card.get("skill_kind") or "").upper() == "DECISION_PROGRAM"
    }
    if not decision_ids:
        raise SkillCandidateValidationError("admission contains no Decision Program")
    prompt = prompts.skill_candidate(sample.question, sample.options, cards, audits)
    response = client.json(prompt=prompt, system=prompts.SYSTEM_SKILL, image_paths=[sample.image_path], max_tokens=max_tokens, required_keys={"answer", "observations", "claims", "skill_uses"}, repair_prompt=prompts.compact_retry(prompt))
    initial = SourceHypothesis.from_payload("skill", response.payload)
    error = _skill_candidate_error(initial, set(admitted_ids), decision_ids)
    card = initial
    if error:
        repair_prompt = prompts.skill_candidate_repair(
            sample.question, sample.options, cards, initial.to_dict()
        )
        repaired = client.json(
            prompt=repair_prompt,
            system=prompts.SYSTEM_SKILL,
            image_paths=[sample.image_path],
            max_tokens=max_tokens,
            required_keys={"answer", "observations", "claims", "skill_uses"},
            repair_prompt=prompts.compact_retry(repair_prompt),
        )
        card = SourceHypothesis.from_payload("skill", repaired.payload)
        card.provenance["skill_candidate_repair_used"] = True
        repaired_error = _skill_candidate_error(card, set(admitted_ids), decision_ids)
        if repaired_error:
            raise SkillCandidateValidationError(
                f"invalid Skill Candidate after repair: {repaired_error}"
            )
    card = enforce_skill_candidate(
        card,
        admitted_skill_ids=set(admitted_ids),
        decision_skill_ids=decision_ids,
    )
    admission_mode = "FORCED" if any(
        getattr(audit.admission_mode, "value", audit.admission_mode) == "FORCED"
        for audit in audits
    ) else "NORMAL"
    card.provenance["skill_admission_mode"] = admission_mode
    return card
