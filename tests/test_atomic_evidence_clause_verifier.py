import json

from eviscale.contracts import (
    AnswerMode,
    AnswerOption,
    AtomicEvidence,
    ClauseLogic,
    ClauseTruth,
    InferenceInput,
    OptionClause,
    QueryPolarity,
    QuestionSemantics,
    TaskCapabilities,
)
from eviscale.prompting import CCEAPromptMask, PromptComposer
from eviscale.stages.evidence_adjudication import (
    build_answer_bundles,
    clause_verdict_schema,
    parse_clause_verdict,
)


class Adapter:
    pass


def _clauses():
    return {
        "A": [OptionClause("A_CL1", "A", "three pins", ClauseLogic.ATOMIC)],
        "C": [OptionClause("C_CL1", "C", "round package", ClauseLogic.ATOMIC)],
    }


def _valid_payload(**overrides):
    payload = {
        "clause_id": "A_CL1",
        "truth": "ENTAILED",
        "decisive_evidence_ids": ["AE1"],
        "opposing_evidence_ids": [],
        "rejected_evidence": [],
        "nei_reason": None,
    }
    payload.update(overrides)
    return payload


def test_clause_verdict_accepts_multiple_decisive_and_opposing_evidence():
    verdict = parse_clause_verdict(
        _valid_payload(
            decisive_evidence_ids=["AE1", "AE2"],
            opposing_evidence_ids=["AE3"],
        ),
        clause_id="A_CL1",
        evidence_ids={"AE1", "AE2", "AE3"},
    )

    assert verdict.truth is ClauseTruth.ENTAILED
    assert verdict.decisive_evidence_ids == ["AE1", "AE2"]
    assert verdict.opposing_evidence_ids == ["AE3"]


def test_non_nei_without_decisive_evidence_is_schema_downgraded():
    verdict = parse_clause_verdict(
        _valid_payload(truth="CONTRADICTED", decisive_evidence_ids=[]),
        clause_id="A_CL1",
        evidence_ids={"AE1"},
    )

    assert verdict.truth is ClauseTruth.NEI
    assert verdict.nei_reason == "SCHEMA_DOWNGRADE"
    assert "non_nei_without_decisive_evidence" in verdict.diagnostics


def test_evidence_cannot_be_decisive_and_rejected():
    verdict = parse_clause_verdict(
        _valid_payload(
            rejected_evidence=[{
                "evidence_id": "AE1",
                "reason_code": "IMAGE_REFUTED",
            }]
        ),
        clause_id="A_CL1",
        evidence_ids={"AE1"},
    )
    assert verdict.truth is ClauseTruth.NEI
    assert verdict.nei_reason == "SCHEMA_DOWNGRADE"


def test_rejected_counterevidence_may_remain_in_opposing_list():
    verdict = parse_clause_verdict(
        _valid_payload(
            opposing_evidence_ids=["AE2"],
            rejected_evidence=[{
                "evidence_id": "AE2",
                "reason_code": "IMAGE_REFUTED",
            }],
        ),
        clause_id="A_CL1",
        evidence_ids={"AE1", "AE2"},
    )
    assert verdict.truth is ClauseTruth.ENTAILED
    assert verdict.opposing_evidence_ids == ["AE2"]
    assert not verdict.diagnostics


def test_nei_requires_a_bounded_reason():
    verdict = parse_clause_verdict(
        _valid_payload(
            truth="NEI",
            decisive_evidence_ids=[],
            nei_reason="INSUFFICIENT_EVIDENCE",
        ),
        clause_id="A_CL1",
        evidence_ids={"AE1"},
    )
    assert verdict.truth is ClauseTruth.NEI
    assert verdict.nei_reason == "INSUFFICIENT_EVIDENCE"
    assert not verdict.diagnostics


def test_clause_verdict_schema_locks_one_clause_and_all_evidence_ids():
    schema = clause_verdict_schema("clause_a", ["AE1", "AE2"])
    assert schema["properties"]["clause_id"]["enum"] == ["clause_a"]
    decisive = schema["properties"]["decisive_evidence_ids"]
    assert decisive["items"]["enum"] == ["AE1", "AE2"]
    assert "results" not in schema["properties"]


def test_independent_clause_prompt_is_blind_and_contains_full_typed_pool():
    evidence = [
        AtomicEvidence(
            "AE1",
            "The object has three pins.",
            "pin_count",
            ["raw"],
            "RAW_TRANSFER",
            {
                "transfer_condition": "The current outline matches.",
                "transfer_limit": "Family only.",
            },
        ),
        AtomicEvidence(
            "AE2",
            "The package is round.",
            "package_shape",
            ["skill"],
            "SKILL_APPLICATION",
            {"skill_id": "S1", "applicability": "APPLICABLE"},
        ),
    ]
    query = InferenceInput(
        sample_id="sample-1",
        task="test",
        question="Which statement is true?",
        capabilities=TaskCapabilities((), AnswerMode.MULTIPLE_CHOICE),
        options=(AnswerOption("A", "three pins"), AnswerOption("C", "round package")),
    )
    clauses = _clauses()
    mask = CCEAPromptMask.create(query, {"A", "C"}, clauses, opaque=True)
    system, prompt = PromptComposer(Adapter()).clause_verifier(
        evidence,
        clauses["A"][0],
        mask=mask,
    )
    payload, _ = json.JSONDecoder().raw_decode(prompt)

    assert set(payload) == {"atomic_evidence", "clause"}
    assert len(payload["atomic_evidence"]) == 2
    assert payload["clause"]["text"] == "three pins"
    assert "baseline" not in prompt
    assert '"raw"' not in prompt.lower()
    assert '"skill"' not in prompt.lower()
    assert "A_CL1" not in prompt
    assert "CONTRADICTED" in system
    assert "missing" in system.lower()
    assert "re-inspect the current image" in system.lower()


def test_bundle_uses_direct_vlm_truth_and_python_polarity():
    clauses = _clauses()
    verdicts = {
        "A_CL1": _valid_payload(),
        "C_CL1": {
            "truth": "NEI",
            "decisive_evidence_ids": [],
            "nei_reason": "INSUFFICIENT_EVIDENCE",
        },
    }
    bundles = build_answer_bundles(
        {"A", "C"},
        clauses,
        verdicts,
        semantics=QuestionSemantics(QueryPolarity.SELECT_TRUE, "test"),
    )

    assert bundles["A"].status.value == "FULL"
    assert bundles["C"].status.value == "NEI"
