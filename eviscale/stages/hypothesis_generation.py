from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, MutableMapping

from eviscale.contracts import AnswerValue, InferenceInput, SourceHypothesis


AnswerParser = Callable[[Mapping[str, Any], InferenceInput], AnswerValue]
HypothesisValidator = Callable[[SourceHypothesis], SourceHypothesis]


def generate_source_hypothesis(
    source: str,
    payload: Mapping[str, Any],
    *,
    query: InferenceInput,
    parse_answer: AnswerParser,
    provenance: Mapping[str, Any] | None = None,
    validator: HypothesisValidator | None = None,
) -> SourceHypothesis:
    """Compile one source response and lock its answer exactly once."""
    answer = parse_answer(payload, query)
    normalized: MutableMapping[str, Any] = dict(payload)
    normalized["locked_answer"] = answer.to_dict()
    normalized.pop("answer", None)
    card = SourceHypothesis.from_payload(source, dict(normalized))
    card.provenance.update(dict(provenance or {}))
    return validator(card) if validator is not None else card


def run_source_separated_generation(
    query: InferenceInput,
    *,
    payloads: Mapping[str, Mapping[str, Any]],
    parse_answer: AnswerParser,
    validators: Mapping[str, HypothesisValidator] | None = None,
    provenance: Mapping[str, Mapping[str, Any]] | None = None,
) -> Dict[str, SourceHypothesis]:
    """Compile Baseline, Raw and Skill responses without cross-source access."""
    expected_sources = ("baseline", "raw", "skill")
    unknown = set(payloads) - set(expected_sources)
    if unknown:
        raise ValueError(f"unsupported hypothesis sources: {sorted(unknown)}")
    validators = validators or {}
    provenance = provenance or {}
    return {
        source: generate_source_hypothesis(
            source,
            payloads[source],
            query=query,
            parse_answer=parse_answer,
            provenance=provenance.get(source),
            validator=validators.get(source),
        )
        for source in expected_sources
        if source in payloads
    }
