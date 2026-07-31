from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from eviscale.contracts import (
    AdmittedExperience,
    AnswerMode,
    AnswerValue,
    ExperienceRecord,
    InferenceInput,
    TaskCapabilities,
)


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_source_admission_gate.py"
)
SPEC = importlib.util.spec_from_file_location("source_admission_gate", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)
CAPABILITIES = TaskCapabilities((), AnswerMode.MULTIPLE_CHOICE)


def admitted(sample_id: str, score: float) -> AdmittedExperience:
    problem = InferenceInput(
        sample_id=sample_id,
        task="test",
        question="q",
        capabilities=CAPABILITIES,
    )
    experience = ExperienceRecord(
        experience_id=sample_id,
        problem=problem,
        answer=AnswerValue("A", "alpha", option_id="A"),
    )
    return AdmittedExperience(experience=experience, criteria=(), score=score)


class FakePolicy:
    def admit(self, query, experiences, audit_feedback=None):
        del query, experiences, audit_feedback
        return [admitted("best", 0.9), admitted("second", 0.8)]

    def retrieve_skill_cards(
        self,
        bank_payload,
        signature,
        *,
        top_k,
        question,
        options,
        audit_feedback=None,
    ):
        del bank_payload, signature, question, options, audit_feedback
        return [
            {"skill_id": f"skill-{index}", "retrieval_rank": index}
            for index in range(1, top_k + 1)
        ]


def test_raw_gate_bypass_uses_top_retrieval_without_audit() -> None:
    query = InferenceInput(
        sample_id="current",
        task="test",
        question="q",
        capabilities=CAPABILITIES,
    )

    result = MODULE.admit_raw_without_gate(
        policy=FakePolicy(),
        query=query,
        experiences=[],
    )

    assert [row.experience.problem.sample_id for row in result["admitted"]] == ["best"]
    metadata = result["admitted"][0].metadata
    assert metadata["gate_bypassed"] is True
    assert metadata["prompt_payload"]["raw_transfer_used"] is True
    assert result["diagnostics"]["gate_enabled"] is False


def test_skill_gate_bypass_uses_top_three_retrieved_cards() -> None:
    query = InferenceInput(
        sample_id="current",
        task="test",
        question="q",
        capabilities=CAPABILITIES,
    )

    result = MODULE.admit_skills_without_gate(
        policy=FakePolicy(),
        query=query,
        skills=[{"skill_id": "input"}],
        retrieval_top_k=6,
        admitted_limit=3,
    )

    assert [row["skill_id"] for row in result["admitted"]] == [
        "skill-1",
        "skill-2",
        "skill-3",
    ]
    assert all(row["gate_bypassed"] is True for row in result["admitted"])
    assert result["diagnostics"]["gate_enabled"] is False


def test_route_summary_uses_route_candidate_accuracy() -> None:
    rows = [
        {"sample_id": "s1", "gold": "A", "answer": "A"},
        {"sample_id": "s2", "gold": "B", "answer": "A"},
        {"sample_id": "s3", "gold": "C", "answer": None},
    ]

    summary = MODULE.summarize_route_rows(rows)

    assert summary["sample_count"] == 3
    assert summary["active_count"] == 2
    assert summary["coverage"] == pytest.approx(2 / 3)
    assert summary["candidate_accuracy"] == pytest.approx(1 / 3)
    assert summary["active_accuracy"] == pytest.approx(1 / 2)
