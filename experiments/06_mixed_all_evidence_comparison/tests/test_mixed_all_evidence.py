import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[1]
MODULE_ROOT = ROOT
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from eviscale.contracts import (
    AnswerMode,
    AnswerOption,
    InferenceInput,
    MediaAsset,
    Modality,
    TaskCapabilities,
)
from mixed_all_evidence import (
    paired_reference_comparison,
    prepare_one_shot_request,
    run_one_shot,
    select_first_round_admission,
    summarize_results,
    validate_source_trace_contract,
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


def admission():
    return {
        "raw_experiences": [{
            "experience": {
                "experience_id": "history-1",
                "problem": {
                    "sample_id": "history-1",
                    "question": "Historical question",
                    "media_assets": [{
                        "asset_id": "image-1",
                        "modality": "image",
                        "uri": "historical.png",
                    }],
                },
                "answer": {"content": "SOT-23"},
            },
            "metadata": {"prompt_payload": {
                "visual_signature": {"pin_count": "3"},
                "raw_transfer_used": True,
                "blocked_fields": ["function"],
            }},
        }],
        "admitted_skills": [{
            "skill_id": "skill-1",
            "required_visual_fields": ["pin_count"],
            "applicability_conditions": ["Pins are visible."],
            "procedure": ["Count the pins."],
            "failure_boundaries": ["Pins are obscured."],
        }],
    }


def test_request_uses_first_round_admission_and_sanitized_material():
    first = admission()
    row = {"adjudication": {"audit_rounds": [{"round_index": 1, "admission": first}]}}
    request = prepare_one_shot_request(query(), select_first_round_admission(row))
    serialized = json.dumps(request.payload)
    assert request.image_paths == ("current.png", "historical.png")
    assert request.payload["raw_memory"][0]["historical_label_text"] == "SOT-23"
    assert request.payload["skills"][0]["procedure"] == ["Count the pins."]
    assert "support_sample_ids" not in serialized
    assert "gold_answer" not in serialized


class FakeClient:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def generate_json(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(payload={"answer": self.answer})


def test_one_shot_uses_job_seed_and_frozen_budget():
    client = FakeClient("B")
    answer = run_one_shot(
        client,
        prepare_one_shot_request(query(), admission()),
        seed=313,
        max_tokens=100,
        retry_max_tokens=300,
    )
    assert answer == "B"
    assert client.calls[0]["seed"] == 313
    assert client.calls[0]["temperature"] == 0.0
    assert client.calls[0]["top_p"] == 1.0


def test_source_contract_binds_trace_model_seed_and_samples():
    rows = [{"sample_id": "s1", "admission": {}}, {"sample_id": "s2", "admission": {}}]
    digest = hashlib.sha256(b"trace").hexdigest()
    contract = {
        "trace_sha256": digest,
        "model": "provider/model",
        "base_seed": 213,
        "expected_samples": 2,
        "sample_ids": ["s1", "s2"],
        "available_sample_ids": ["s1", "s2"],
        "skipped_sample_ids": [],
        "completed": 2,
        "skipped": 0,
        "source_job_id": "eviscale-model-seed213",
    }
    result = validate_source_trace_contract(
        rows=rows,
        expected_sample_ids=["s1", "s2"],
        actual_trace_sha256=digest,
        contract=contract,
        requested_model="provider/model",
        base_seed=213,
    )
    assert result["source_job_id"] == "eviscale-model-seed213"
    with pytest.raises(ValueError, match="source base seed mismatch"):
        validate_source_trace_contract(
            rows=rows,
            expected_sample_ids=["s1", "s2"],
            actual_trace_sha256=digest,
            contract=contract,
            requested_model="provider/model",
            base_seed=313,
        )


def test_reporting_counts_all_expected_samples():
    rows = [
        {"sample_id": "s1", "answer": "A", "correct": True},
        {"sample_id": "s2", "answer": "B", "correct": False},
        {"sample_id": "s3", "skipped": True},
    ]
    report = summarize_results(rows, expected_total=3, reference_metrics={})
    assert report["accuracy"] == pytest.approx(1 / 3)
    assert report["coverage"] == pytest.approx(2 / 3)


def test_paired_comparison_is_sample_aligned():
    rows = [{"sample_id": "s1", "correct": True}]
    references = {
        "s1": {"decision": {"final_answer": "A"}, "gold_answer": {"answer_id": "A"}}
    }
    comparison = paired_reference_comparison(rows, references)
    assert comparison["shared"] == 1
    assert comparison["both_correct"] == 1


def test_example_config_is_portable_and_frozen():
    path = ROOT / "configs" / "development" / "task2_mixed_all_evidence_eval100.example.yaml"
    config = yaml.safe_load(path.read_text())
    assert config["experiment_version"] == "mixed-all-evidence-v1"
    assert config["sampling"] == {"temperature": 0.0, "top_p": 1.0, "seed": 213}
    assert config["token_budgets"] == {"answer": 100, "answer_retry": 300}
    assert "/work/home/" not in path.read_text()
