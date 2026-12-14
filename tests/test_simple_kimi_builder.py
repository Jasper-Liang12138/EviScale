import json
from pathlib import Path

import pytest

from eviscale.adapters.task2.codec import problem_from_record
from eviscale.contracts import SkillBankArtifact
from skill_builders.base import BuildContext
from skill_builders.registry import builder_ids, get_builder
import skill_builders.task2.simple_kimi_v1  # noqa: F401
from skill_builders.task2.simple_kimi_v1.builder import (
    BuildSettings,
    assign_stable_ids,
    chunked,
    correct_option_text,
    duplicate_diagnostics,
    first_level_prompt,
    group_training_samples,
    second_level_prompt,
    stable_skill_id,
    validate_skill,
)


def problem(question="Identify the package.", answer="A", sample_id="s1"):
    return problem_from_record({
        "sample_id": sample_id,
        "task": "task2",
        "split": "train",
        "question_type": "choice",
        "question": question,
        "options": [["A", "DIP"], ["B", "SOIC"]],
        "answer": answer,
        "image_path": f"{sample_id}.png",
    })


def skill(**overrides):
    payload = {
        "visual_dimensions": ["pin_count"],
        "required_visual_fields": ["pin_count"],
        "applicability_conditions": ["Pins are visible."],
        "procedure": ["Count current-image pins."],
        "failure_boundaries": ["Pins are obscured."],
        "support_sample_ids": ["s1", "s2"],
    }
    payload.update(overrides)
    return payload


@pytest.mark.parametrize(("question", "expected"), [
    ("Which routing pattern is shown?", "routing"),
    ("What is this component used for?", "application_function"),
    ("Which category does it belong to?", "component_family"),
    ("Which component is left of the IC?", "relational_structure"),
    ("Identify the package.", "package_recognition"),
])
def test_group_training_samples_uses_task2_policy(question, expected):
    grouped = group_training_samples([problem(question=question)])
    assert [key for key, rows in grouped.items() if rows] == [expected]


def test_correct_option_text_uses_typed_gold_answer():
    assert correct_option_text(problem(answer="B")) == "SOIC"


def test_correct_option_text_rejects_missing_gold():
    sample = problem_from_record({"sample_id": "x", "question": "q", "options": [["A", "x"]]})
    with pytest.raises(ValueError, match="no correct option text"):
        correct_option_text(sample)


def test_chunked_preserves_order():
    rows = [problem(sample_id=f"s{i}") for i in range(5)]
    assert [[row.sample_id for row in batch] for batch in chunked(rows, 2)] == [["s0", "s1"], ["s2", "s3"], ["s4"]]


def test_chunked_rejects_nonpositive_size():
    with pytest.raises(ValueError, match="positive"):
        chunked([], 0)


def test_validate_skill_normalizes_schema():
    row = validate_skill(skill(), intent="package_recognition", allowed_sample_ids={"s1", "s2"})
    assert row["question_intent"] == "package_recognition"
    assert row["procedure"] == ["Count current-image pins."]


@pytest.mark.parametrize(("payload", "message"), [
    ({}, "missing fields"),
    (skill(support_sample_ids=["s1"]), "at least two"),
    (skill(support_sample_ids=["s1", "outside"]), "outside"),
    (skill(procedure=[]), "must not be empty"),
    (skill(procedure=["The answer is A"]), "answer-letter leakage"),
])
def test_validate_skill_rejects_invalid_rows(payload, message):
    with pytest.raises(ValueError, match=message):
        validate_skill(payload, intent="package_recognition", allowed_sample_ids={"s1", "s2"})


def test_stable_skill_id_is_deterministic():
    row = validate_skill(skill(), intent="package_recognition", allowed_sample_ids={"s1", "s2"})
    assert stable_skill_id(row) == stable_skill_id(dict(row))


def test_stable_skill_id_does_not_depend_on_support_provenance():
    left = validate_skill(skill(), intent="package_recognition", allowed_sample_ids={"s1", "s2"})
    right = dict(left, support_sample_ids=["s3", "s4"])
    assert stable_skill_id(left) == stable_skill_id(right)


def test_assign_stable_ids_suffixes_exact_duplicates():
    row = validate_skill(skill(), intent="package_recognition", allowed_sample_ids={"s1", "s2"})
    output = assign_stable_ids([row, row])
    assert output[0]["skill_id"] != output[1]["skill_id"]
    assert output[1]["skill_id"].endswith("-02")


def test_duplicate_diagnostics_reports_exact_procedures():
    rows = assign_stable_ids([
        validate_skill(skill(), intent="package_recognition", allowed_sample_ids={"s1", "s2"}),
        validate_skill(skill(applicability_conditions=["Different condition"]), intent="package_recognition", allowed_sample_ids={"s1", "s2"}),
    ])
    report = duplicate_diagnostics(rows)
    assert len(report["exact_procedure_groups"]) == 1


def test_prompts_keep_answers_as_text_not_letters():
    prompt = first_level_prompt("package_recognition", [problem(answer="B")])
    assert '"correct_option_text": "SOIC"' in prompt
    assert '"answer": "B"' not in prompt


def test_second_level_prompt_requests_broad_output():
    prompt = second_level_prompt("routing", [skill()], (3, 5))
    assert "approximately 3 to 5" in prompt
    assert "Merge only true semantic duplicates" in prompt


def test_builder_registry_has_only_simple_kimi_task2_builder():
    assert "task2.simple_kimi_v1" in builder_ids()
    assert "task2.v42" not in builder_ids()
    assert get_builder("task2.simple_kimi_v1").builder_version == "simple_kimi_v1"


def test_build_settings_converts_paths(tmp_path):
    payload = {
        key: str(tmp_path / key)
        for key in ("manifest", "image_root", "out", "provisional_out", "trace_out", "coverage_out", "duplicate_report_out")
    }
    settings = BuildSettings.from_payload(payload)
    assert isinstance(settings.manifest, Path)
    assert settings.model == "moonshotai/kimi-k2.5"


def test_existing_43_card_bank_loads_when_available():
    path = Path("/work/home/EviScale/artifacts/development/task2_simple_kimi_v1/skill_bank.json")
    if not path.exists():
        pytest.skip("formal artifact is external to the source checkout")
    artifact = SkillBankArtifact.from_payload(json.loads(path.read_text()))
    assert artifact.builder_id == "task2.simple_kimi_v1"
    assert len(artifact.skills) == 43
    counts = {}
    for row in artifact.skills:
        counts[row["question_intent"]] = counts.get(row["question_intent"], 0) + 1
    assert counts == {
        "application_function": 14,
        "component_family": 13,
        "relational_structure": 8,
        "package_recognition": 5,
        "routing": 3,
    }
