from types import SimpleNamespace

import pytest

from eviscale.adapters.task2.admission import Task2AdmissionPolicy
from eviscale.adapters.task2.contracts import SkillAdmissionAudit
from eviscale.config import EviScaleConfig
from eviscale.contracts import (
    AdmissionMode, AnswerMode, AnswerOption, FailureBoundaryStatus,
    GateDecision, InferenceInput, Modality, TaskCapabilities,
)


def card(skill_id, intent="package_recognition", required=("pin_count",), procedure=None):
    return {
        "skill_id": skill_id,
        "question_intent": intent,
        "visual_dimensions": list(required),
        "required_visual_fields": list(required),
        "applicability_conditions": [f"{intent} conditions"],
        "procedure": procedure or [f"{intent} procedure {skill_id}"],
        "failure_boundaries": ["evidence unclear"],
        "support_sample_ids": ["s1", "s2"],
    }


def audit(skill_id, decision=GateDecision.APPLICABLE, fields=(), relevance="yes", evidence="yes", score=0.5, rank=1):
    return SkillAdmissionAudit(
        skill_id=skill_id,
        gate_decision=decision,
        failure_boundary_status=FailureBoundaryStatus.CLEAR,
        matched_visual_fields=list(fields),
        question_relevance=relevance,
        required_evidence_present=evidence,
        schema_match_score=score,
        retrieval_score=score,
        retrieval_rank=rank,
    )


def query():
    return InferenceInput(
        sample_id="q", task="task2", question="Identify the package.",
        capabilities=TaskCapabilities((Modality.TEXT, Modality.IMAGE), AnswerMode.MULTIPLE_CHOICE),
        options=(AnswerOption("A", "DIP"), AnswerOption("B", "SOIC"), AnswerOption("E", "None")),
        metadata={"visual_signature": {"pin_count": "8", "pin_layout": "dual inline"}},
    )


def test_deduplicate_only_removes_duplicate_ids():
    policy = Task2AdmissionPolicy()
    rows = [card("same"), card("same", procedure=["better"]), card("other", procedure=["package_recognition procedure same"])]
    assert [row["skill_id"] for row in policy.deduplicate_skill_cards(rows)] == ["same", "other"]


def test_retrieval_prefers_same_intent_before_higher_other_intent_score():
    policy = Task2AdmissionPolicy()
    bank = {"skills": [card("same"), card("other", intent="routing")]}
    rows = policy.retrieve_skill_cards(bank, {"pin_count": "8"}, top_k=2, question="Identify package", options=[])
    assert [row["skill_id"] for row in rows] == ["same", "other"]


def test_retrieval_fills_from_other_intents():
    policy = Task2AdmissionPolicy()
    bank = {"skills": [card("same"), card("r1", "routing"), card("r2", "routing")]}
    rows = policy.retrieve_skill_cards(bank, {"pin_count": "8"}, top_k=3, question="Identify package", options=[])
    assert rows[0]["skill_id"] == "same"
    assert {row["skill_id"] for row in rows[1:]} == {"r1", "r2"}


def test_retrieval_uses_seventy_percent_visual_overlap():
    policy = Task2AdmissionPolicy()
    rows = policy.retrieve_skill_cards({"skills": [card("full", required=("pin_count",)), card("half", required=("pin_count", "orientation"))]}, {"pin_count": "8"}, top_k=2, question="Identify package", options=[])
    by_id = {row["skill_id"]: row for row in rows}
    assert by_id["full"]["schema_match_score"] == 1.0
    assert by_id["half"]["schema_match_score"] == 0.5


@pytest.mark.parametrize("top_k", [1, 2, 6])
def test_retrieval_respects_top_k(top_k):
    rows = Task2AdmissionPolicy().retrieve_skill_cards({"skills": [card(f"s{i}") for i in range(8)]}, {"pin_count": "8"}, top_k=top_k, question="Identify package", options=[])
    assert len(rows) == top_k


def test_parse_gate_defaults_missing_rows_to_uncertain():
    rows = Task2AdmissionPolicy().parse_skill_gate_audits({}, [{"skill_id": "s", "retrieval_score": 0.4}])
    assert rows[0].gate_decision is GateDecision.UNCERTAIN
    assert rows[0].retrieval_score == 0.4


def test_triggered_boundary_forces_reject():
    payload = {"gate_results": [{"skill_id": "s", "gate_decision": "APPLICABLE", "failure_boundary_status": "TRIGGERED"}]}
    rows = Task2AdmissionPolicy().parse_skill_gate_audits(payload, [{"skill_id": "s"}])
    assert rows[0].gate_decision is GateDecision.REJECT


def test_selection_prefers_applicable_over_uncertain():
    rows = Task2AdmissionPolicy().select_diverse_skills([audit("u", GateDecision.UNCERTAIN, score=1), audit("a", score=0)], limit=1)
    assert rows[0].skill_id == "a"


def test_selection_uses_dimension_complementarity():
    rows = Task2AdmissionPolicy().select_diverse_skills([
        audit("pin", fields=("pin_count",), score=1),
        audit("duplicate", fields=("pin_count",), score=.9),
        audit("shape", fields=("package_shape",), score=.8),
    ], limit=2)
    assert [row.skill_id for row in rows] == ["pin", "shape"]


def test_non_reject_is_admitted_even_when_relevance_is_no():
    rows = Task2AdmissionPolicy().select_diverse_skills([audit("s", relevance="no", evidence="no")], limit=3)
    assert [row.skill_id for row in rows] == ["s"]


def test_all_reject_abstains():
    rows = Task2AdmissionPolicy().select_diverse_skills([audit("s", GateDecision.REJECT)], limit=3)
    assert rows == []


def test_selection_never_exceeds_three_when_called_with_formal_limit():
    rows = Task2AdmissionPolicy().select_diverse_skills([audit(f"s{i}", fields=(f"f{i}",)) for i in range(6)], limit=3)
    assert len(rows) == 3
    assert all(row.admission_mode is AdmissionMode.NORMAL for row in rows)


def test_prepare_admitted_cards_preserves_simple_schema():
    policy = Task2AdmissionPolicy()
    output = policy.prepare_admitted_skill_cards([card("s")], [audit("s")], {})
    assert output[0]["procedure"]
    assert output[0]["admission_mode"] == "NORMAL"
    assert "skill_kind" not in output[0]


class FakeClient:
    def generate_json(self, **kwargs):
        cards = kwargs["prompt"]
        assert "candidate_skills" in cards
        return {"gate_results": [{
            "skill_id": "s", "gate_decision": "APPLICABLE",
            "failure_boundary_status": "CLEAR", "matched_visual_fields": ["pin_count"],
            "question_relevance": "yes", "required_evidence_present": "yes",
        }]}


def test_runtime_admission_reports_gate_and_counts():
    policy = Task2AdmissionPolicy()
    policy.bind_runtime(FakeClient(), EviScaleConfig())
    result = policy.admit_skills(query(), [card("s")])
    assert result["diagnostics"]["retrieved_count"] == 1
    assert result["diagnostics"]["admitted_count"] == 1
    assert result["diagnostics"]["gate_decision_counts"]["APPLICABLE"] == 1
    assert not result["diagnostics"]["skill_abstained"]
