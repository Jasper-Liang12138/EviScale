from types import SimpleNamespace
from unittest.mock import patch

from pcb_aha.adapters.task2 import Task2Adapter
from pcb_aha.config import AHAConfig
from pcb_aha.contracts import (
    AdmissionResult,
    AnswerValue,
    AnswerBundle,
    BundleStatus,
    CCEADecision,
    ClauseLogic,
    ClauseTruth,
    ClauseVerdict,
    DecisionStatus,
    InvalidAnswerAudit,
    OptionClause,
    SourceEvidenceBundle,
    SourceHypothesis,
)
from pcb_aha.pipeline import AHAPipeline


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

    def adjudicate(
        query,
        hypotheses,
        *,
        defer_grounded_all_invalid=False,
        defer_unresolved_for_retry=False,
    ):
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

    pipeline = AHAPipeline(
        adapter=adapter,
        client=Client(),
        experience_store=EmptyStore(),
        skill_store=EmptyStore(),
        artifact_writer=Writer(),
        config=AHAConfig(max_audit_rounds=2),
    )
    generated = []

    def generate(query, admission, *, audit_feedback=None, excluded_answer_ids=None):
        generated.append((audit_feedback, set(excluded_answer_ids or ())))
        return second

    pipeline._adjudicate = adjudicate
    pipeline._generate_hypotheses = generate
    pipeline._strict_from_candidate_archive = lambda query, archive: CCEADecision(
        DecisionStatus.RESOLVED_BY_FORCED_CHOICE,
        "B",
        DecisionStatus.UNRESOLVED,
        forced_choice_used=True,
    )
    with patch(
        "pcb_aha.pipeline.run_experience_admission",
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


def test_evidence_gap_triggers_one_retry_and_temporarily_avoids_nei_answer():
    adapter = Task2Adapter(semantic_parser=FakeSemanticParser())
    problem = adapter.to_problem({
        "sample_id": "gap",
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
    clause = OptionClause("B:clause:1", "B", "Two pins", ClauseLogic.ATOMIC)
    verdict = ClauseVerdict(
        "B:clause:1",
        ClauseTruth.NEI,
        nei_reason="INSUFFICIENT_EVIDENCE",
    )
    calls = []

    def adjudicate(query, hypotheses, **kwargs):
        answers = {
            card.locked_answer.answer_id
            for card in hypotheses.values()
            if card.locked_answer is not None
        }
        calls.append((answers, set(hypotheses), kwargs))
        if answers == {"B"}:
            return (
                CCEADecision(
                    DecisionStatus.UNRESOLVED,
                    None,
                    DecisionStatus.UNRESOLVED,
                    tied_answers=["B"],
                ),
                {
                    "clauses": {"B": [clause]},
                    "clause_verdicts": {clause.clause_id: verdict},
                    "atomic_evidence": [],
                    "bundles": {"B": AnswerBundle("B", BundleStatus.NEI)},
                    "invalid_audits": [],
                    "grounded_all_invalid": False,
                },
            )
        assert answers == {"B", "C"}
        return (
            CCEADecision(
                DecisionStatus.RESOLVED_BY_EVIDENCE,
                "B",
                DecisionStatus.RESOLVED_BY_EVIDENCE,
            ),
            {
                "clauses": {},
                "clause_verdicts": {},
                "atomic_evidence": [],
                "bundles": {
                    "B": AnswerBundle("B", BundleStatus.FULL),
                    "C": AnswerBundle("C", BundleStatus.INVALID),
                },
                "invalid_audits": [],
                "grounded_all_invalid": False,
            },
        )

    pipeline = AHAPipeline(
        adapter=adapter,
        client=Client(),
        experience_store=EmptyStore(),
        skill_store=EmptyStore(),
        artifact_writer=Writer(),
        config=AHAConfig(max_audit_rounds=2),
    )
    generated = []

    def generate(query, admission, *, audit_feedback=None, excluded_answer_ids=None):
        generated.append((audit_feedback, set(excluded_answer_ids or ())))
        return second

    pipeline._adjudicate = adjudicate
    pipeline._generate_hypotheses = generate
    with patch(
        "pcb_aha.pipeline.run_experience_admission",
        return_value=AdmissionResult(),
    ):
        result = pipeline.run_problem(
            problem,
            initial_hypotheses=first,
            initial_admission={},
        )

    assert result.decision.final_answer == "B"
    assert [answers for answers, _, _ in calls] == [
        {"B"},
        {"B", "C"},
    ]
    assert calls[1][1] == {"initial:baseline", "retry:baseline"}
    assert result.adjudication["bundles"]["B"].status is BundleStatus.FULL
    assert result.adjudication["bundles"]["C"].status is BundleStatus.INVALID
    assert set(result.adjudication["audit_rounds"][1].hypotheses) == {
        "initial:baseline",
        "retry:baseline",
    }
    assert generated[0][1] == {"B"}
    assert generated[0][0]["missing_conditions"] == ["Two pins"]
    assert generated[0][0]["evidence_gap"]["nei_reason_distribution"] == {
        "INSUFFICIENT_EVIDENCE": 1
    }
    audit_loop = result.adjudication["audit_loop"]
    assert audit_loop["trigger_type"] == "EVIDENCE_GAP"
    assert audit_loop["round_count"] == 2
    assert audit_loop["exploration_avoid_answers"] == ["B"]
    assert audit_loop["persistent_excluded_answers"] == []


def test_evidence_gap_keeps_invalid_exclusion_separate_from_nei_avoidance():
    adapter = Task2Adapter(semantic_parser=FakeSemanticParser())
    problem = adapter.to_problem({
        "sample_id": "mixed-gap",
        "question": "Which description is correct?",
        "options": [["A", "One pin"], ["B", "Two pins"], ["C", "Three pins"]],
        "image_path": "x.png",
    })
    option_by_id = {option.option_id: option for option in problem.options}
    first = {
        "baseline": SourceHypothesis("baseline", AnswerValue.for_option(option_by_id["B"])),
        "raw": SourceHypothesis("raw", AnswerValue.for_option(option_by_id["C"])),
    }
    second = {
        "baseline": SourceHypothesis("baseline", AnswerValue.for_option(option_by_id["A"]))
    }
    invalid = InvalidAnswerAudit(
        answer="C",
        option_text="Three pins",
        expression_truth=ClauseTruth.CONTRADICTED,
        reason_code="grounded_counterevidence",
        failed_clauses=[{"source_span": "Three pins"}],
        evidence_ids=["AE1"],
    )
    clause = OptionClause("B:clause:1", "B", "Two pins", ClauseLogic.ATOMIC)
    verdict = ClauseVerdict(
        clause.clause_id,
        ClauseTruth.NEI,
        nei_reason="NO_RELEVANT_EVIDENCE",
    )

    def adjudicate(query, hypotheses, **kwargs):
        answers = {
            card.locked_answer.answer_id
            for card in hypotheses.values()
            if card.locked_answer is not None
        }
        if answers == {"B", "C"}:
            return (
                CCEADecision(
                    DecisionStatus.UNRESOLVED,
                    None,
                    DecisionStatus.UNRESOLVED,
                    tied_answers=["B"],
                ),
                {
                    "clauses": {"B": [clause]},
                    "clause_verdicts": {clause.clause_id: verdict},
                    "atomic_evidence": [],
                    "bundles": {
                        "B": AnswerBundle("B", BundleStatus.NEI),
                        "C": AnswerBundle("C", BundleStatus.INVALID),
                    },
                    "invalid_audits": [invalid],
                    "grounded_all_invalid": False,
                },
            )
        return (
            CCEADecision(
                DecisionStatus.RESOLVED_BY_EVIDENCE,
                "A",
                DecisionStatus.RESOLVED_BY_EVIDENCE,
            ),
            {
                "clauses": {},
                "clause_verdicts": {},
                "atomic_evidence": [],
                "bundles": {"A": AnswerBundle("A", BundleStatus.FULL)},
                "invalid_audits": [],
                "grounded_all_invalid": False,
            },
        )

    pipeline = AHAPipeline(
        adapter=adapter,
        client=Client(),
        experience_store=EmptyStore(),
        skill_store=EmptyStore(),
        artifact_writer=Writer(),
        config=AHAConfig(max_audit_rounds=2),
    )
    generated = []

    def generate(query, admission, *, audit_feedback=None, excluded_answer_ids=None):
        generated.append(set(excluded_answer_ids or ()))
        return second

    pipeline._adjudicate = adjudicate
    pipeline._generate_hypotheses = generate
    pipeline._strict_from_candidate_archive = lambda query, archive: CCEADecision(
        DecisionStatus.RESOLVED_BY_FORCED_CHOICE,
        "B",
        DecisionStatus.UNRESOLVED,
        forced_choice_used=True,
    )
    with patch(
        "pcb_aha.pipeline.run_experience_admission",
        return_value=AdmissionResult(),
    ):
        result = pipeline.run_problem(
            problem,
            initial_hypotheses=first,
            initial_admission={},
        )

    assert generated == [{"B", "C"}]
    audit_loop = result.adjudication["audit_loop"]
    assert audit_loop["persistent_excluded_answers"] == ["C"]
    assert audit_loop["exploration_avoid_answers"] == ["B"]


def test_evidence_gap_retry_abstention_uses_initial_candidate_archive():
    adapter = Task2Adapter(semantic_parser=FakeSemanticParser())
    problem = adapter.to_problem({
        "sample_id": "gap-abstain",
        "question": "Which description is correct?",
        "options": [["A", "One pin"], ["B", "Two pins"], ["C", "Three pins"]],
        "image_path": "x.png",
    })
    option_by_id = {option.option_id: option for option in problem.options}
    first = {
        "baseline": SourceHypothesis("baseline", AnswerValue.for_option(option_by_id["B"]))
    }
    clause = OptionClause("B:clause:1", "B", "Two pins", ClauseLogic.ATOMIC)
    verdict = ClauseVerdict(
        clause.clause_id,
        ClauseTruth.NEI,
        nei_reason="INSUFFICIENT_EVIDENCE",
    )

    def adjudicate(query, hypotheses, **kwargs):
        return (
            CCEADecision(
                DecisionStatus.UNRESOLVED,
                None,
                DecisionStatus.UNRESOLVED,
                tied_answers=["B"],
            ),
            {
                "clauses": {"B": [clause]},
                "clause_verdicts": {clause.clause_id: verdict},
                "atomic_evidence": [],
                "bundles": {"B": AnswerBundle("B", BundleStatus.NEI)},
                "invalid_audits": [],
                "grounded_all_invalid": False,
            },
        )

    pipeline = AHAPipeline(
        adapter=adapter,
        client=Client(),
        experience_store=EmptyStore(),
        skill_store=EmptyStore(),
        artifact_writer=Writer(),
        config=AHAConfig(max_audit_rounds=2),
    )
    pipeline._adjudicate = adjudicate
    pipeline._generate_hypotheses = lambda *args, **kwargs: {
        source: SourceHypothesis(source, None, abstain=True)
        for source in ("baseline", "raw", "skill")
    }
    pipeline._strict_from_candidate_archive = lambda query, archive: CCEADecision(
        DecisionStatus.RESOLVED_BY_FORCED_CHOICE,
        "B",
        DecisionStatus.UNRESOLVED,
        forced_choice_used=True,
    )
    with patch(
        "pcb_aha.pipeline.run_experience_admission",
        return_value=AdmissionResult(),
    ):
        result = pipeline.run_problem(
            problem,
            initial_hypotheses=first,
            initial_admission={},
        )

    assert result.decision.final_answer == "B"
    assert result.adjudication["audit_loop"]["retry_outcome"] == "NO_NEW_CANDIDATE"
    assert result.adjudication["audit_loop"]["round_count"] == 2


def test_audit_round_limit_is_one_or_two():
    AHAConfig(max_audit_rounds=1)
    AHAConfig(max_audit_rounds=2)
    try:
        AHAConfig(max_audit_rounds=3)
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
    pipeline = AHAPipeline(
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
