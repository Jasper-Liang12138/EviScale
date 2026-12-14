from eviscale.adapters.task2.adapter import Task2Adapter
from eviscale.contracts import (
    EviScaleResult, AnswerOption, AnswerValue, CCEADecision, DecisionStatus,
    SourceHypothesis,
)


def answer(letter):
    return AnswerValue.for_option(AnswerOption(letter, letter))


def result(sample_id, gold="A", skill="A", admitted=1, gate=None, intent="package_recognition", raw_mode="TRANSFER"):
    hypotheses = {
        "baseline": SourceHypothesis("baseline", answer("B")),
        "raw": SourceHypothesis("raw", answer("B")),
        "skill": SourceHypothesis("skill", answer(skill)) if skill else SourceHypothesis("skill", None, abstain=True),
    }
    return EviScaleResult(
        sample_id=sample_id,
        gold_answer=answer(gold),
        hypotheses=hypotheses,
        decision=CCEADecision(
            DecisionStatus.RESOLVED_BY_EVIDENCE, "A",
            DecisionStatus.RESOLVED_BY_EVIDENCE,
        ),
        admission={"diagnostics": {
            "question_intent": intent,
            "retrieved_count": 6,
            "admitted_count": admitted,
            "gate_decision_counts": gate or {"APPLICABLE": 1, "UNCERTAIN": 0, "REJECT": 5},
            "raw": {"raw_mode": raw_mode},
        }},
        adjudication={},
    )


def test_reporting_tracks_skill_active_coverage():
    metrics = Task2Adapter().report_metrics([result("1"), result("2", skill=None, admitted=0)])
    assert metrics["skill_active_count"] == 1
    assert metrics["skill_active_coverage"] == 0.5
    assert metrics["skill_abstain_rate"] == 0.5


def test_reporting_tracks_candidate_accuracy():
    metrics = Task2Adapter().report_metrics([result("1"), result("2", skill="B")])
    assert metrics["skill_candidate_accuracy"] == 0.5


def test_reporting_tracks_admission_distribution():
    metrics = Task2Adapter().report_metrics([result("1", admitted=1), result("2", admitted=3)])
    assert metrics["skill_admission_count_distribution"] == {"0": 0, "1": 1, "2": 0, "3": 1}


def test_reporting_aggregates_gate_decisions():
    metrics = Task2Adapter().report_metrics([result("1"), result("2")])
    assert metrics["skill_gate_decision_counts"] == {"APPLICABLE": 2, "UNCERTAIN": 0, "REJECT": 10}


def test_reporting_tracks_unique_skill_rescue():
    metrics = Task2Adapter().report_metrics([result("1", gold="A", skill="A")])
    assert metrics["skill_unique_correct_count"] == 1


def test_reporting_tracks_raw_transfer_and_current_only_modes():
    metrics = Task2Adapter().report_metrics([
        result("1", raw_mode="TRANSFER"),
        result("2", raw_mode="CURRENT_ONLY"),
    ])
    assert metrics["raw_transfer_count"] == 1
    assert metrics["raw_current_only_count"] == 1
    assert metrics["raw_current_only_rate"] == 0.5
