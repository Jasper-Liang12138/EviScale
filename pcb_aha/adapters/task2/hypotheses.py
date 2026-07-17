from __future__ import annotations

from typing import Any, Dict, Iterable, List, Set

from pcb_aha.contracts import (
    AnswerMode,
    AnswerOption,
    InferenceInput,
    MediaAsset,
    Modality,
    SourceHypothesis,
    TaskCapabilities,
)

from . import legacy_prompts as prompts
from .adapter import Task2Adapter


class SkillCandidateValidationError(ValueError):
    pass


def _query(sample: Any) -> InferenceInput:
    if isinstance(sample, InferenceInput):
        return sample
    if hasattr(sample, "to_inference_input"):
        return sample.to_inference_input()
    options = tuple(
        AnswerOption(str(row[0]).upper(), str(row[1])) for row in sample.options
    )
    image_path = str(getattr(sample, "image_path", ""))
    return InferenceInput(
        sample_id=str(getattr(sample, "sample_id", "sample")),
        task="task2",
        question=str(sample.question),
        capabilities=TaskCapabilities(
            modalities=(Modality.TEXT, Modality.IMAGE),
            answer_mode=AnswerMode.MULTIPLE_CHOICE,
        ),
        media_assets=(MediaAsset("image", Modality.IMAGE, image_path),)
        if image_path else (),
        options=options,
    )


def _card(source: str, payload: Dict[str, Any], sample: Any) -> SourceHypothesis:
    query = _query(sample)
    answer = Task2Adapter().parse_answer(payload, query)
    normalized = dict(payload)
    normalized.pop("answer", None)
    normalized["locked_answer"] = answer.to_dict()
    return SourceHypothesis.from_payload(source, normalized)


def compile_task2_hypothesis(
    source: str, payload: Dict[str, Any], sample: Any
) -> SourceHypothesis:
    return _card(source, payload, sample)


def _skill_candidate_error(
    card: SourceHypothesis,
    admitted_skill_ids: Set[str],
    decision_skill_ids: Set[str],
) -> str | None:
    used_ids = {use.skill_id for use in card.skill_uses if use.skill_id}
    referenced_ids = set(card.skill_ids) | used_ids
    illegal_ids = referenced_ids - admitted_skill_ids
    answer_id = card.locked_answer.answer_id if card.locked_answer else None
    if not admitted_skill_ids:
        return "no_admitted_skills"
    if illegal_ids:
        return "unadmitted_skill_reference"
    if answer_id not in {"A", "B", "C", "D"}:
        return "skill_answer_must_be_a_to_d"
    if not card.skill_uses:
        return "missing_skill_uses"
    if any(not use.operation_result.strip() for use in card.skill_uses):
        return "missing_skill_operation_result"
    if any(use.mapped_option != answer_id for use in card.skill_uses):
        return "skill_use_option_mismatch"
    decision_uses = [
        use for use in card.skill_uses if use.skill_id in decision_skill_ids
    ]
    if not decision_uses:
        return "missing_decision_skill_use"
    if any(not use.intermediate_concept.strip() for use in decision_uses):
        return "missing_decision_intermediate_concept"
    return None


def enforce_skill_candidate(
    card: SourceHypothesis,
    *,
    admitted_skill_ids: Set[str],
    decision_skill_ids: Set[str] | None = None,
) -> SourceHypothesis:
    decision_ids = set(
        admitted_skill_ids if decision_skill_ids is None else decision_skill_ids
    )
    error = _skill_candidate_error(card, admitted_skill_ids, decision_ids)
    if error:
        card.locked_answer = None
        card.abstain = True
        card.diagnostics.append(error)
    return card


def request_baseline(client: Any, sample: Any, *, max_tokens: int) -> SourceHypothesis:
    query = _query(sample)
    options = [(row.option_id, row.content) for row in query.options]
    prompt = prompts.baseline_candidate(query.question, options)
    response = client.json(
        prompt=prompt,
        system=prompts.SYSTEM_BASELINE,
        image_paths=[asset.uri for asset in query.media_assets],
        max_tokens=max_tokens,
        required_keys={"answer", "observations", "claims"},
        repair_prompt=prompts.compact_retry(prompt),
    )
    return _card("baseline", response.payload, query)


def request_raw(
    client: Any,
    sample: Any,
    exemplar: Any,
    filtered_case: Any,
    *,
    max_tokens: int,
) -> SourceHypothesis:
    query = _query(sample)
    options = [(row.option_id, row.content) for row in query.options]
    images = [asset.uri for asset in query.media_assets]
    if exemplar is not None:
        images.extend(asset.uri for asset in _query(exemplar).media_assets)
    prompt = prompts.raw_candidate(query.question, options, filtered_case)
    response = client.json(
        prompt=prompt,
        system=prompts.SYSTEM_RAW,
        image_paths=images,
        max_tokens=max_tokens,
        required_keys={"answer", "observations", "claims"},
        repair_prompt=prompts.compact_retry(prompt),
    )
    card = _card("raw", response.payload, query)
    card.provenance["raw_transfer_used"] = filtered_case.raw_transfer_used
    return card


def request_skill(
    client: Any,
    sample: Any,
    cards: List[Dict[str, Any]],
    audits: List[Any],
    *,
    max_tokens: int,
) -> SourceHypothesis:
    if not cards:
        raise ValueError("forced skill admission requires a non-empty Skill Bank")
    query = _query(sample)
    options = [(row.option_id, row.content) for row in query.options]
    admitted_ids = {str(card.get("skill_id")) for card in cards}
    decision_ids = {
        str(card.get("skill_id"))
        for card in cards
        if str(card.get("skill_kind") or "").upper() == "DECISION_PROGRAM"
    }
    if not decision_ids:
        raise SkillCandidateValidationError("admission contains no Decision Program")
    prompt = prompts.skill_candidate(query.question, options, cards, audits)
    response = client.json(
        prompt=prompt,
        system=prompts.SYSTEM_SKILL,
        image_paths=[asset.uri for asset in query.media_assets],
        max_tokens=max_tokens,
        required_keys={"answer", "observations", "claims", "skill_uses"},
        repair_prompt=prompts.compact_retry(prompt),
    )
    card = _card("skill", response.payload, query)
    error = _skill_candidate_error(card, admitted_ids, decision_ids)
    if error:
        repair_prompt = prompts.skill_candidate_repair(
            query.question, options, cards, card.to_dict()
        )
        repaired = client.json(
            prompt=repair_prompt,
            system=prompts.SYSTEM_SKILL,
            image_paths=[asset.uri for asset in query.media_assets],
            max_tokens=max_tokens,
            required_keys={"answer", "observations", "claims", "skill_uses"},
            repair_prompt=prompts.compact_retry(repair_prompt),
        )
        card = _card("skill", repaired.payload, query)
        card.provenance["skill_candidate_repair_used"] = True
        repaired_error = _skill_candidate_error(card, admitted_ids, decision_ids)
        if repaired_error:
            raise SkillCandidateValidationError(
                f"invalid Skill Candidate after repair: {repaired_error}"
            )
    admission_mode = "FORCED" if any(
        getattr(audit.admission_mode, "value", audit.admission_mode) == "FORCED"
        for audit in audits
    ) else "NORMAL"
    card.provenance["skill_admission_mode"] = admission_mode
    return enforce_skill_candidate(
        card,
        admitted_skill_ids=admitted_ids,
        decision_skill_ids=decision_ids,
    )
