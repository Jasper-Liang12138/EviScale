from eviscale.contracts import (
    AnswerBundle,
    AnswerMode,
    AnswerOption,
    AnswerValue,
    AtomicEvidence,
    BundleStatus,
    CCEADecision,
    ClauseLogic,
    ClauseTruth,
    DecisionStatus,
    InferenceInput,
    Modality,
    OptionClause,
    QueryPolarity,
    QuestionSemantics,
    SourceHypothesis,
    TaskCapabilities,
)
from eviscale.stages.evidence_adjudication import (
    build_answer_bundles,
    build_invalid_answer_audits,
    parse_clause_verdicts,
    run_forced_choice,
    select_by_evidence,
)


def clause(answer="B", logic=ClauseLogic.ATOMIC):
    return OptionClause(f"{answer}_CL1", answer, "Visible pins", logic, 0, 12)


def test_clause_verdicts_sanitize_unknown_clauses_and_evidence():
    clauses = {"B": [clause("B")], "C": [clause("C")]}
    verdicts = parse_clause_verdicts(
        {
            "results": [
                {
                    "clause_id": "B_CL1",
                    "truth": "ENTAILED",
                    "evidence_ids": ["AE1", "AE9"],
                },
                {
                    "clause_id": "D_CL1",
                    "truth": "ENTAILED",
                    "evidence_ids": ["AE1"],
                },
            ]
        },
        clauses=clauses,
        evidence_ids={"AE1"},
    )

    assert verdicts["B_CL1"].truth is ClauseTruth.ENTAILED
    assert verdicts["B_CL1"].evidence_ids == ["AE1"]
    assert verdicts["C_CL1"].truth is ClauseTruth.NEI
    assert "D_CL1" not in verdicts


def test_missing_evidence_is_nei_not_invalid():
    clauses = {"B": [clause("B")]}
    bundle = build_answer_bundles(
        {"B"},
        clauses,
        {"B_CL1": {"truth": "NEI", "evidence_ids": []}},
        semantics=QuestionSemantics(QueryPolarity.SELECT_TRUE, "test"),
    )["B"]

    assert bundle.status is BundleStatus.NEI
    assert bundle.expression_truth is ClauseTruth.NEI


def test_explicit_counterevidence_is_invalid():
    clauses = {"B": [clause("B")]}
    bundle = build_answer_bundles(
        {"B"},
        clauses,
        {"B_CL1": {"truth": "CONTRADICTED", "evidence_ids": ["AE1"]}},
        semantics=QuestionSemantics(QueryPolarity.SELECT_TRUE, "test"),
    )["B"]

    assert bundle.status is BundleStatus.INVALID
    assert bundle.expression_truth is ClauseTruth.CONTRADICTED


def test_grounded_invalid_audit_requires_cited_atomic_evidence():
    option = AnswerOption("B", "Visible pins")
    query = InferenceInput(
        sample_id="x",
        task="task",
        question="Which statement is true?",
        capabilities=TaskCapabilities((Modality.IMAGE,), AnswerMode.MULTIPLE_CHOICE),
        options=(option,),
    )
    hypothesis = SourceHypothesis(
        "baseline",
        AnswerValue.for_option(option),
        observations=[{"text": "No pins", "dimension": "pin_count"}],
    )
    evidence = [AtomicEvidence("AE1", "Pins are absent", "pin_count", ["baseline"])]
    clauses = {"B": [clause("B")]}
    verdicts = {
        "B_CL1": {"truth": "CONTRADICTED", "evidence_ids": ["AE1"]}
    }
    bundles = build_answer_bundles(
        {"B"},
        clauses,
        verdicts,
        semantics=QuestionSemantics(QueryPolarity.SELECT_TRUE, "test"),
    )

    audits = build_invalid_answer_audits(
        query,
        proposed_answers={"B"},
        bundles=bundles,
        clauses=clauses,
        verdicts=verdicts,
        hypotheses={"baseline": hypothesis},
        evidence=evidence,
        semantics=QuestionSemantics(QueryPolarity.SELECT_TRUE, "test"),
    )

    assert [audit.answer for audit in audits] == ["B"]
    assert audits[0].reason_code == "grounded_counterevidence"
    assert audits[0].evidence_ids == ["AE1"]


def test_full_beats_partial_without_evidence_or_source_counting():
    bundles = {
        "B": AnswerBundle("B", BundleStatus.PARTIAL, evidence_ids=["AE1"]),
        "C": AnswerBundle("C", BundleStatus.FULL, evidence_ids=["AE2"]),
    }

    decision = select_by_evidence(bundles, proposed_answers={"B", "C"})

    assert decision.final_answer == "C"
    assert decision.status is DecisionStatus.RESOLVED_BY_EVIDENCE


def test_forced_choice_is_strictly_limited_to_tie_set():
    unresolved_decision = CCEADecision(
        DecisionStatus.UNRESOLVED,
        None,
        DecisionStatus.UNRESOLVED,
        tied_answers=["B", "C"],
    )
    resolved_decision = CCEADecision(
        DecisionStatus.UNRESOLVED,
        None,
        DecisionStatus.UNRESOLVED,
        tied_answers=["B", "C"],
    )

    unresolved = run_forced_choice(unresolved_decision, {"winner": "A"})
    resolved = run_forced_choice(resolved_decision, {"winner": "C"})

    assert unresolved.final_answer is None
    assert resolved.final_answer == "C"
    assert resolved.forced_choice_used
