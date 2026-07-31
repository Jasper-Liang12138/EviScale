import pytest

from eviscale.adapters.task2 import legacy_prompts
from eviscale.adapters.task2.adapter import Task2Adapter
from eviscale.adapters.task2.hypotheses import enforce_skill_candidate
from eviscale.contracts import (
    AnswerMode, AnswerOption, AnswerValue, InferenceInput, Modality,
    SourceHypothesis, TaskCapabilities,
)


def hypothesis(answer="A", skill_id="s", observed_fields=None, operation_result="counted pins", mapped_option="A"):
    return SourceHypothesis.from_payload("skill", {
        "locked_answer": AnswerValue.for_option(AnswerOption(answer, answer)).to_dict(),
        "skill_uses": [{
            "skill_id": skill_id,
            "observed_fields": ["pin_count"] if observed_fields is None else observed_fields,
            "operation_result": operation_result,
            "intermediate_concept": "",
            "mapped_option": mapped_option,
        }],
    })


def validate(card):
    return enforce_skill_candidate(card, admitted_skill_ids={"s"}, allowed_answer_ids={"A", "B", "C", "D"})


def test_valid_simple_skill_candidate_remains_locked():
    card = validate(hypothesis())
    assert card.locked_answer.answer_id == "A"
    assert not card.abstain


@pytest.mark.parametrize(("card", "diagnostic"), [
    (hypothesis(skill_id="other"), "unadmitted_skill_reference"),
    (hypothesis(answer="E", mapped_option="E"), "skill_answer_must_be_current_non_special_option"),
    (SourceHypothesis("skill", AnswerValue.for_option(AnswerOption("A", "A"))), "missing_skill_uses"),
    (hypothesis(observed_fields=[]), "missing_skill_observed_fields"),
    (hypothesis(operation_result=""), "missing_skill_operation_result"),
    (hypothesis(mapped_option="B"), "skill_use_option_mismatch"),
])
def test_invalid_skill_candidate_abstains(card, diagnostic):
    result = validate(card)
    assert result.locked_answer is None
    assert result.abstain
    assert diagnostic in result.diagnostics


def test_adapter_validator_uses_current_non_special_options():
    query = InferenceInput(
        sample_id="q", task="task2", question="q",
        capabilities=TaskCapabilities((Modality.TEXT,), AnswerMode.MULTIPLE_CHOICE),
        options=(AnswerOption("X", "first"), AnswerOption("Y", "second"), AnswerOption("E", "none")),
    )
    admission = type("Admission", (), {"admitted_skills": [{"skill_id": "s"}]})()
    validator = Task2Adapter().hypothesis_validator("skill", admission, query)
    card = hypothesis(answer="X", mapped_option="X")
    assert validator(card).locked_answer.answer_id == "X"


def test_skill_schema_keeps_trace_fields_without_decision_program():
    schema = Task2Adapter().hypothesis_schema("skill")
    assert "skill_uses" in schema
    assert "intermediate_concept" in schema["skill_uses"][0]
    assert "DECISION_PROGRAM" not in str(schema)


def test_skill_prompt_uses_one_to_three_simple_cards():
    prompt = legacy_prompts.skill_candidate("q", [("A", "a")], [{"skill_id": "s"}], [])
    assert "one to three admitted skills" in prompt
    assert "DECISION_PROGRAM" not in prompt
    assert "VISUAL_PRIMITIVE" not in prompt
    assert "FORCED" not in prompt


def test_skill_repair_prompt_requires_current_image_trace():
    prompt = legacy_prompts.skill_candidate_repair("q", [("A", "a")], [{"skill_id": "s"}], {})
    assert "observed_fields" in prompt
    assert "operation_result" in prompt
    assert "mapped_option equal to answer" in prompt
