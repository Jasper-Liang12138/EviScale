import json

import pytest

from eviscale.adapters.task2 import Task2Adapter
from eviscale.contracts import (
    AnswerMode,
    AnswerOption,
    InferenceInput,
    MediaAsset,
    Modality,
    TaskCapabilities,
)
from scripts.analysis.exp2_2a_source_heterogeneity import (
    _live_usage_by_slot,
    build_candidate_plan,
    build_live_request,
    compute_method_metrics,
    freeze_source_trace,
    mcnemar_exact,
    validate_frozen_rows,
)


def _query():
    return InferenceInput(
        sample_id="sample-1",
        task="task2",
        question="Which option matches the visible component?",
        capabilities=TaskCapabilities(
            modalities=(Modality.TEXT, Modality.IMAGE),
            answer_mode=AnswerMode.MULTIPLE_CHOICE,
        ),
        media_assets=(MediaAsset("image-1", Modality.IMAGE, "sample.png"),),
        options=(
            AnswerOption("A", "Option A"),
            AnswerOption("B", "Option B"),
            AnswerOption("C", "Option C"),
        ),
    )


def test_candidate_plan_has_one_shared_anchor_and_four_live_calls():
    plan = build_candidate_plan()

    assert [row.slot for row in plan["direct_repeat"]] == ["D1", "D2", "D3"]
    assert [row.slot for row in plan["prompt_diverse"]] == ["P1", "P2", "P3"]
    assert [row.slot for row in plan["aha_sources"]] == [
        "Baseline",
        "Raw",
        "Skill",
    ]
    assert plan["direct_repeat"][0].frozen_source == "baseline"
    assert plan["prompt_diverse"][0].frozen_source == "baseline"
    assert [row.slot for rows in plan.values() for row in rows if row.live] == [
        "D2",
        "D3",
        "P2",
        "P3",
    ]
    assert sum(row.max_tokens for row in plan["direct_repeat"]) == 4000
    assert sum(row.max_tokens for row in plan["prompt_diverse"]) == 4000
    assert {row.temperature for rows in plan.values() for row in rows} == {0.8}
    assert {row.top_p for rows in plan.values() for row in rows} == {0.95}


def test_repeat_direct_uses_identical_prompt_and_diverse_direct_changes_only_protocol():
    plan = build_candidate_plan()
    adapter = Task2Adapter(semantic_parser=False)
    d2 = build_live_request(_query(), plan["direct_repeat"][1], adapter)
    d3 = build_live_request(_query(), plan["direct_repeat"][2], adapter)
    p2 = build_live_request(_query(), plan["prompt_diverse"][1], adapter)
    p3 = build_live_request(_query(), plan["prompt_diverse"][2], adapter)

    assert d2.system == d3.system
    assert d2.prompt == d3.prompt
    assert p2.system != p3.system
    assert p2.prompt == d2.prompt
    assert p3.prompt == d2.prompt
    assert "Structural verifier protocol" in p2.system
    assert "Skeptical counterfactual protocol" in p3.system

    for request in (d2, d3, p2, p3):
        prompt_payload = json.loads(request.prompt.splitlines()[0])
        assert prompt_payload["admitted_raw"] == []
        assert prompt_payload["admitted_skills"] == []
        assert "gold" not in request.prompt.lower()
        assert request.image_paths == ("sample.png",)


def test_freeze_source_trace_strips_gold_and_reproduces_frozen_candidates(tmp_path):
    source = tmp_path / "trace.jsonl"
    frozen = tmp_path / "candidates.jsonl"
    rows = [
        {
            "sample_id": "s1",
            "gold_answer": {"answer_id": "A"},
            "hypotheses": {
                "baseline": {"locked_answer": {"answer_id": "A"}, "abstain": False},
                "raw": {"locked_answer": {"answer_id": "B"}, "abstain": False},
                "skill": {"locked_answer": None, "abstain": True},
            },
            "decision": {"answer": {"answer_id": "A"}},
        },
        {
            "sample_id": "s2",
            "gold_answer": {"answer_id": "C"},
            "hypotheses": {
                "baseline": {"locked_answer": {"answer_id": "A"}, "abstain": False},
                "raw": {"locked_answer": {"answer_id": "C"}, "abstain": False},
                "skill": {"locked_answer": {"answer_id": "C"}, "abstain": False},
            },
            "decision": {"answer": {"answer_id": "B"}},
        },
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))

    summary = freeze_source_trace(source, frozen, expected_count=2)
    frozen_rows = [json.loads(line) for line in frozen.read_text().splitlines()]

    assert summary == {
        "sample_count": 2,
        "candidate_coverage_count": 2,
        "candidate_coverage": 1.0,
        "ccea_correct_count": 1,
        "ccea_accuracy": 0.5,
    }
    assert frozen_rows[0]["answers"] == {
        "baseline": "A",
        "raw": "B",
        "skill": None,
    }
    assert all("gold" not in row for row in frozen_rows)


def test_live_inference_rows_reject_gold_leakage():
    with pytest.raises(ValueError, match="gold"):
        validate_frozen_rows(
            [{"sample_id": "s1", "answers": {"baseline": "A"}, "gold": "A"}]
        )


def test_method_metrics_cover_unique_correct_error_correlation_and_diversity():
    rows = [
        {"gold": "A", "answers": {"x": "A", "y": "B", "z": "B"}},
        {"gold": "C", "answers": {"x": "A", "y": "C", "z": "C"}},
        {"gold": "D", "answers": {"x": "A", "y": "A", "z": "A"}},
        {"gold": "B", "answers": {"x": None, "y": "B", "z": "C"}},
    ]

    metrics = compute_method_metrics(rows, slots=("x", "y", "z"))

    assert metrics["candidate_coverage"] == 0.75
    assert metrics["unique_correct_rate"] == 0.5
    assert metrics["slot_metrics"]["x"]["unique_correct_rate"] == 0.25
    assert metrics["slot_metrics"]["y"]["unique_correct_rate"] == 0.25
    assert metrics["slot_metrics"]["x"]["abstain_rate"] == 0.25
    assert metrics["disagreement_rate"] == 0.75
    assert metrics["average_unique_answer_count"] == 1.75
    assert metrics["answer_diversity"] == 0.375
    assert metrics["answer_pattern_counts"] == {
        "all_same": 1,
        "two_same_one_different": 2,
        "all_different": 0,
        "has_abstain": 1,
    }
    assert set(metrics["pairwise_error_correlation"]) == {"x__y", "x__z", "y__z"}


def test_mcnemar_exact_is_symmetric_and_handles_no_disagreement():
    assert mcnemar_exact([True, True], [True, True])["p_value"] == 1.0
    forward = mcnemar_exact(
        [True, True, False, False], [False, True, True, True]
    )
    reverse = mcnemar_exact(
        [False, True, True, True], [True, True, False, False]
    )
    assert forward["p_value"] == reverse["p_value"]
    assert forward["discordant"] == 3


def test_live_usage_is_aggregated_by_candidate_slot():
    rows = [
        {
            "results": {
                "D2": {
                    "response_diagnostics": {
                        "usage_total": {
                            "prompt_tokens": 100,
                            "completion_tokens": 20,
                            "total_tokens": 120,
                            "reported_cost": 0.01,
                        }
                    }
                },
                "P3": {
                    "response_diagnostics": {
                        "usage_total": {
                            "prompt_tokens": 90,
                            "completion_tokens": 10,
                            "total_tokens": 100,
                            "reported_cost": 0.02,
                        }
                    }
                },
            }
        },
        {
            "results": {
                "D2": {
                    "response_diagnostics": {
                        "usage_total": {
                            "prompt_tokens": 80,
                            "completion_tokens": 30,
                            "total_tokens": 110,
                            "reported_cost": 0.03,
                        }
                    }
                }
            }
        },
    ]

    usage = _live_usage_by_slot(rows)

    assert usage["D2"] == {
        "prompt_tokens": 180,
        "completion_tokens": 50,
        "total_tokens": 230,
        "reported_cost": pytest.approx(0.04),
    }
    assert usage["D3"]["total_tokens"] == 0
    assert usage["P3"]["reported_cost"] == pytest.approx(0.02)
