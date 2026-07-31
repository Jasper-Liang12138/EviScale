import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

EXPERIMENT_MODULE_ROOT = (
    Path(__file__).resolve().parents[1] / "eviscale" / "experiments"
)
if str(EXPERIMENT_MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_MODULE_ROOT))

from eviscale.contracts import (
    AnswerMode,
    AnswerOption,
    InferenceInput,
    MediaAsset,
    Modality,
    TaskCapabilities,
)
from all_evidence_oneshot import (
    paired_reference_comparison,
    prepare_one_shot_request,
    run_one_shot,
    select_first_round_admission,
    summarize_results,
)


def query():
    return InferenceInput(
        sample_id="sample-1",
        task="task2",
        question="Which package is shown?",
        capabilities=TaskCapabilities(
            modalities=(Modality.TEXT, Modality.IMAGE),
            answer_mode=AnswerMode.MULTIPLE_CHOICE,
        ),
        media_assets=(MediaAsset("image", Modality.IMAGE, "current.png"),),
        options=(AnswerOption("A", "SOIC"), AnswerOption("B", "DIP")),
    )


def first_round_admission():
    return {
        "raw_experiences": [{
            "experience": {
                "experience_id": "history-1",
                "problem": {
                    "sample_id": "history-1",
                    "question": "Which historical package is shown?",
                    "options": [{"option_id": "E", "content": "leak"}],
                    "media_assets": [{
                        "asset_id": "image-1",
                        "modality": "image",
                        "uri": "historical.png",
                    }],
                },
                "answer": {
                    "answer_id": "C",
                    "content": "SOT-23",
                    "option_id": "C",
                },
                "metadata": {},
            },
            "metadata": {
                "prompt_payload": {
                    "historical_answer": "C",
                    "historical_options": ["leak"],
                    "historical_question": "Which historical package is shown?",
                    "visual_signature": {"pin_count": "3"},
                    "raw_transfer_used": True,
                    "blocked_fields": ["function"],
                    "partial_fields": ["orientation"],
                },
                "raw_retrieval_rank": 1,
            },
        }],
        "admitted_skills": [{
            "skill_id": "skill-1",
            "question_intent": "package_recognition",
            "required_visual_fields": ["pin_count"],
            "applicability_conditions": ["Pins are visible."],
            "procedure": ["Count the pins."],
            "failure_boundaries": ["Pins are obscured."],
            "support_sample_ids": ["must-not-leak"],
            "retrieval_score": 0.99,
        }],
    }


def test_selects_first_round_admission_instead_of_audit_updated_top_level():
    first = first_round_admission()
    row = {
        "admission": {"raw_experiences": [{"wrong": True}]},
        "adjudication": {
            "audit_rounds": [
                {"round_index": 1, "admission": first},
                {"round_index": 2, "admission": {"audit_feedback": "leak"}},
            ]
        },
    }

    assert select_first_round_admission(row) == first


def test_request_contains_only_sanitized_admitted_material_and_images():
    request = prepare_one_shot_request(query(), first_round_admission())
    serialized = json.dumps(request.payload, ensure_ascii=False)

    assert request.image_paths == ("current.png", "historical.png")
    assert request.payload["raw_memory"][0]["historical_label_text"] == "SOT-23"
    assert request.payload["skills"][0]["procedure"] == ["Count the pins."]
    assert request.payload["query"]["options"][0] == {
        "option_id": "A",
        "content": "SOIC",
    }
    for forbidden in (
        "historical_answer",
        "historical_options",
        "support_sample_ids",
        "retrieval_score",
        "gold_answer",
        "hypotheses",
        "atomic_evidence",
        "clause_verdicts",
        "bundles",
        "audit_feedback",
    ):
        assert forbidden not in serialized


class FakeClient:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def generate_json(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(payload={"answer": self.answer})


def test_one_shot_returns_only_valid_short_answer_with_fixed_sampling():
    client = FakeClient("B")
    request = prepare_one_shot_request(query(), first_round_admission())

    answer = run_one_shot(client, request)

    assert answer == "B"
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["max_tokens"] == 100
    assert call["retry_max_tokens"] == 300
    assert call["temperature"] == 0.0
    assert call["top_p"] == 1.0
    assert call["seed"] == 13
    assert call["required_keys"] == {"answer"}
    assert call["response_schema"] == {
        "type": "object",
        "properties": {"answer": {"type": "string", "enum": ["A", "B"]}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    assert "explanation" not in call["prompt"].lower()
    assert "evidence" not in call["response_schema"]["properties"]


def test_one_shot_rejects_answer_outside_current_options():
    client = FakeClient("C")
    request = prepare_one_shot_request(query(), first_round_admission())

    with pytest.raises(ValueError, match="invalid one-shot answer"):
        run_one_shot(client, request)


def test_report_uses_all_100_as_accuracy_denominator_and_compares_references():
    rows = [
        {"sample_id": "s1", "answer": "A", "gold_answer": "A", "correct": True},
        {"sample_id": "s2", "answer": "B", "gold_answer": "A", "correct": False},
        {"sample_id": "s3", "skipped": True, "skip_reason": "network"},
    ]

    report = summarize_results(
        rows,
        expected_total=3,
        reference_metrics={"aha_v6_strict": 0.76, "baseline": 0.73},
    )

    assert report["correct"] == 1
    assert report["accuracy"] == pytest.approx(1 / 3)
    assert report["coverage"] == pytest.approx(2 / 3)
    assert report["skipped"] == 1
    assert report["reference_comparison"]["aha_v6_strict"]["delta"] == pytest.approx(
        (1 / 3) - 0.76
    )


def test_paired_comparison_reports_one_shot_wins_and_regressions():
    rows = [
        {"sample_id": "s1", "correct": True},
        {"sample_id": "s2", "correct": False},
        {"sample_id": "s3", "correct": True},
        {"sample_id": "s4", "correct": False},
    ]
    references = {
        "s1": {"decision": {"final_answer": "A"}, "gold_answer": {"answer_id": "A"}},
        "s2": {"decision": {"final_answer": "A"}, "gold_answer": {"answer_id": "A"}},
        "s3": {"decision": {"final_answer": "B"}, "gold_answer": {"answer_id": "A"}},
        "s4": {"decision": {"final_answer": "B"}, "gold_answer": {"answer_id": "A"}},
    }

    comparison = paired_reference_comparison(rows, references)

    assert comparison == {
        "shared": 4,
        "both_correct": 1,
        "one_shot_only_correct": 1,
        "reference_only_correct": 1,
        "both_wrong": 1,
        "net_gain": 0,
        "one_shot_gain_sample_ids": ["s3"],
        "one_shot_regression_sample_ids": ["s2"],
    }


def test_runner_and_config_are_isolated_from_shg_and_ccea():
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts/aha/run_all_evidence_oneshot.py"
    config_path = (
        root / "configs/development/task2_all_evidence_oneshot_eval100_v1.yaml"
    )

    assert script.exists()
    source = script.read_text(encoding="utf-8")
    for forbidden in (
        "AHAPipeline",
        "SourceHypothesis",
        "evidence_fusion",
        "clause_verifier",
        "run_experience_admission",
    ):
        assert forbidden not in source
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert config["experiment_version"] == "all-evidence-one-shot-v1"
    assert config["sampling"] == {"temperature": 0.0, "top_p": 1.0, "seed": 13}
    assert config["token_budgets"] == {"answer": 100, "answer_retry": 300}
    assert config["input_budget"] == 12000
