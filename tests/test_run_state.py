import json

from eviscale.contracts import (
    EviScaleResult,
    AnswerValue,
    CCEADecision,
    DecisionStatus,
    EvidenceConfidence,
    GroundedEvidence,
    GroundingRef,
    SourceEvidenceBundle,
    SourceHypothesis,
)
from eviscale.run_state import (
    canonical_results,
    canonical_success_rows,
    final_failure_rows,
)


def result_payload(sample_id="s1", final_answer="A"):
    answer = AnswerValue(answer_id="A", content="alpha", option_id="A")
    evidence = GroundedEvidence(
        evidence_id="GE1",
        content="A visible fact.",
        dimension="shape",
        groundings=[GroundingRef("current:image", "center", None)],
        scope="shape",
        confidence=EvidenceConfidence.HIGH,
        ccea_eligible=True,
    )
    result = EviScaleResult(
        sample_id=sample_id,
        gold_answer=answer,
        hypotheses={
            "baseline": SourceHypothesis(
                "baseline",
                answer,
                evidence_ids=["GE1"],
                evidence_bundle=SourceEvidenceBundle(
                    source="baseline",
                    evidence=[evidence],
                    digest="digest",
                ),
            )
        },
        decision=CCEADecision(
            DecisionStatus.RESOLVED_BY_EVIDENCE,
            final_answer,
            DecisionStatus.RESOLVED_BY_EVIDENCE,
        ),
    )
    return result.to_dict()


def test_canonical_rows_use_latest_success_and_ignore_skip():
    first = result_payload(final_answer="A")
    second = result_payload(final_answer="B")
    rows = [
        first,
        {"sample_id": "s1", "skipped": True, "skip_reason": "temporary"},
        second,
    ]

    canonical = canonical_success_rows(rows)

    assert canonical["s1"]["decision"]["final_answer"] == "B"


def test_canonical_results_round_trip_grounded_evidence(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps(result_payload()) + "\n", encoding="utf-8")

    results = canonical_results(path)

    assert len(results) == 1
    hypothesis = results[0].hypotheses["baseline"]
    assert hypothesis.evidence_bundle is not None
    assert hypothesis.evidence_bundle.evidence[0].content == "A visible fact."


def test_final_failures_exclude_samples_with_success():
    attempts = [
        {
            "sample_id": "a",
            "outcome": "FAILED",
            "error_type": "RuntimeError",
            "error": "first",
        },
        {
            "sample_id": "b",
            "outcome": "FAILED",
            "error_type": "ValueError",
            "error": "second",
        },
    ]

    failures = final_failure_rows(["a", "b"], {"a": result_payload("a")}, attempts)

    assert [row["sample_id"] for row in failures] == ["b"]
    assert failures[0]["error_type"] == "ValueError"
