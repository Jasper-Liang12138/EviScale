from types import SimpleNamespace
from unittest.mock import patch

from eviscale.adapters.task2 import Task2Adapter
from eviscale.config import EviScaleConfig
from eviscale.contracts import (
    AdmissionResult,
    AnswerValue,
    AnswerBundle,
    BundleStatus,
    CCEADecision,
    ClauseTruth,
    DecisionStatus,
    InvalidAnswerAudit,
    SourceEvidenceBundle,
    SourceHypothesis,
)
from eviscale.pipeline import EviScalePipeline


class FakeSemanticParser:
    def initialize(self):
        pass


class EmptyStore:
    def list_for(self, query):
        return ()


class Writer:
    def __init__(self):
        self.traces = []

    def write_trace(self, payload):
        self.traces.append(payload)

    def write_report(self, payload):
        pass


class Client:
    def generate_json(self, **kwargs):
        raise AssertionError("VLM should be patched out in this test")

    def call_stats(self):
        return {}


def test_grounded_all_invalid_triggers_exactly_one_full_retry():
    adapter = Task2Adapter(semantic_parser=FakeSemanticParser())
    problem = adapter.to_problem({
        "sample_id": "x",
        "question": "Which description is correct?",
        "options": [["A", "One pin"], ["B", "Two pins"], ["C", "Three pins"]],
        "image_path": "x.png",
    })
    option_by_id = {option.option_id: option for option in problem.options}
    first = {
        "baseline": SourceHypothesis("baseline", AnswerValue.for_option(option_by_id["B"]))
    }
    second = {
        "baseline": SourceHypothesis("baseline", AnswerValue.for_option(option_by_id["C"]))
    }
    invalid = InvalidAnswerAudit(
        answer="B",
        option_text="Two pins",
        expression_truth=ClauseTruth.CONTRADICTED,
        reason_code="grounded_counterevidence",
        failed_clauses=[{"source_span": "Two pins"}],
        evidence_ids=["AE1"],
        missing_evidence_dimensions=["pin_count"],
    )
    calls = []

    def adjudicate(query, hypotheses, *, defer_grounded_all_invalid=False):
        answer = next(iter(hypotheses.values())).locked_answer.answer_id
        calls.append((answer, defer_grounded_all_invalid))
        if answer == "B":
            return (
                CCEADecision(
                    DecisionStatus.UNRESOLVED,
                    None,
                    DecisionStatus.UNRESOLVED,
                    tied_answers=["B"],
                ),
                {
                    "bundles": {"B": AnswerBundle("B", BundleStatus.INVALID)},
                    "invalid_audits": [invalid],
                    "grounded_all_invalid": True,
                },
            )
        return (
            CCEADecision(
                DecisionStatus.RESOLVED_BY_EVIDENCE,
                "C",
                DecisionStatus.RESOLVED_BY_EVIDENCE,
            ),
            {
                "bundles": {"C": AnswerBundle("C", BundleStatus.FULL)},
                "invalid_audits": [],
                "grounded_all_invalid": False,
            },
        )

    pipeline = EviScalePipeline(
        adapter=adapter,
        client=Client(),
        experience_store=EmptyStore(),
        skill_store=EmptyStore(),
        artifact_writer=Writer(),
        config=EviScaleConfig(max_audit_rounds=2),
    )
    generated = []

    def generate(query, admission, *, audit_feedback=None, excluded_answer_ids=None):
        generated.append((audit_feedback, set(excluded_answer_ids or ())))
        return second

    pipeline._adjudicate = adjudicate
    pipeline._generate_hypotheses = generate
    with patch(
        "eviscale.pipeline.run_experience_admission",
        return_value=AdmissionResult(),
    ):
        result = pipeline.run_problem(
            problem,
            initial_hypotheses=first,
            initial_admission={},
        )

    assert result.decision.final_answer == "C"
    assert calls == [("B", True), ("C", False)]
    assert generated[0][1] == {"B"}
    assert generated[0][0]["failed_clauses"] == ["Two pins"]
    assert generated[0][0]["missing_evidence_dimensions"] == ["pin_count"]
    assert result.adjudication["audit_loop"]["round_count"] == 2


def test_audit_round_limit_is_one_or_two():
    EviScaleConfig(max_audit_rounds=1)
    EviScaleConfig(max_audit_rounds=2)
    try:
        EviScaleConfig(max_audit_rounds=3)
    except ValueError:
        pass
    else:
        raise AssertionError("three-round exclusion must not be supported")


def test_invalid_repaired_source_abstains_without_aborting_other_sources():
    adapter = Task2Adapter(semantic_parser=FakeSemanticParser())
    problem = adapter.to_problem({
        "sample_id": "repair-abstain",
        "question": "Which description is correct?",
        "options": [["A", "One pin"], ["B", "Two pins"]],
        "image_path": "x.png",
    })
    option = next(row for row in problem.options if row.option_id == "B")
    pipeline = EviScalePipeline(
        adapter=adapter,
        client=SimpleNamespace(
            generate_json=lambda **kwargs: {
                "answer": "B",
                "observations": [],
                "claims": [],
                "skill_uses": [],
            },
            call_stats=lambda: {},
        ),
        experience_store=EmptyStore(),
        skill_store=EmptyStore(),
        artifact_writer=Writer(),
    )
    admission = AdmissionResult(admitted_skills=[{"skill_id": "S1"}])

    def source_grounded(source, query, admission, **kwargs):
        bundle = SourceEvidenceBundle(source=source, digest=source)
        if source == "skill":
            return SourceHypothesis("skill", None, evidence_bundle=bundle, abstain=True)
        return SourceHypothesis(
            source, AnswerValue.for_option(option), evidence_bundle=bundle
        )

    pipeline._source_grounded_for_source = source_grounded
    hypotheses = pipeline._generate_hypotheses(
        problem.to_inference_input(), admission
    )

    assert hypotheses["baseline"].locked_answer.answer_id == "B"
    assert hypotheses["raw"].locked_answer.answer_id == "B"
    assert hypotheses["skill"].abstain is True
