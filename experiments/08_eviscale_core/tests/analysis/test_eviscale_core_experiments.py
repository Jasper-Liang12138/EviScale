from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


SCRIPT_DIR = Path(__file__).resolve().parents[2] / "scripts" / "analysis"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eviscale_core_experiments import (  # noqa: E402
    BM25Index,
    aligned_delta,
    bootstrap_delta,
    bootstrap_indices,
    candidate_slots,
    majority_record,
    match_quantity_control,
    selection_metrics,
    source_private_evidence,
    stable_digest,
    validate_trace_manifest_alignment,
)
from run_eviscale_offline import write_report  # noqa: E402


def _hypothesis(answer: str | None) -> dict:
    return {
        "abstain": answer is None,
        "locked_answer": answer,
        "evidence_bundle": {"evidence": []},
    }


def _candidate_row(
    baseline: str | None,
    raw: str | None,
    skill: str | None,
    *,
    gold: str = "A",
) -> dict:
    return {
        "sample_id": "sample-1",
        "gold_answer": gold,
        "hypotheses": {
            "baseline": _hypothesis(baseline),
            "raw": _hypothesis(raw),
            "skill": _hypothesis(skill),
        },
    }


def _evidence(identifier: str, text: str) -> dict:
    return {
        "evidence_id": identifier,
        "text": text,
        "dimension": "shape",
        "evidence_type": "VISUAL_FACT",
        "proposed_by": [],
        "metadata": {},
    }


def test_candidate_slots_preserve_three_vote_multiplicity() -> None:
    slots = candidate_slots(_candidate_row("A", "A", "B"))
    assert [slot["answer"] for slot in slots] == ["A", "A", "B"]
    assert len({slot["candidate_id"] for slot in slots}) == 3


def test_majority_tie_and_no_vote_are_distinct() -> None:
    run = {
        "run_id": "run",
        "model_id": "model",
        "candidate_seed": 13,
        "trace_sha256": "trace",
        "config_sha256": "config",
    }
    tied = majority_record(_candidate_row("A", "B", None), run=run)
    no_vote = majority_record(_candidate_row(None, None, None), run=run)
    assert tied["tie"] is True
    assert tied["no_vote"] is False
    assert tied["final_answer"] in {"A", "B"}
    assert no_vote["tie"] is False
    assert no_vote["no_vote"] is True
    assert no_vote["final_answer"] is None


def test_formal_trace_may_be_strict_subset_of_source_manifest() -> None:
    validate_trace_manifest_alignment(
        {"s1", "s2"},
        {"train-1", "s1", "s2"},
        expected_count=2,
    )
    with pytest.raises(ValueError, match="outside manifest"):
        validate_trace_manifest_alignment(
            {"s1", "unknown"},
            {"train-1", "s1", "s2"},
            expected_count=2,
        )


def test_bm25_ignores_source_answer_and_gold_fields() -> None:
    first = _evidence("AE1", "three visible pins")
    second = {
        **first,
        "source": "raw",
        "answer": "B",
        "gold": "C",
        "correctness": True,
    }
    assert BM25Index.build([first]).corpus_sha256 == BM25Index.build(
        [second]
    ).corpus_sha256


def test_quantity_match_uses_highest_common_q_and_same_band() -> None:
    local = [
        _evidence("L1", "three visible pins"),
        _evidence("L2", "round package"),
    ]
    shared = [
        _evidence("S1", "three pins are visible"),
        _evidence("S2", "package is round"),
        _evidence("S3", "marking on top"),
    ]
    index = BM25Index.build(local + shared)

    def token_count(items: list[dict] | tuple) -> int:
        return 64 + 10 * len(items)

    match = match_quantity_control(
        local,
        shared,
        clause_text="three pins round package",
        bm25=index,
        local_token_count=token_count,
        shared_token_count=token_count,
    )
    assert match["q"] == 2
    assert len(match["local"]["evidence"]) == 2
    assert len(match["shared"]["evidence"]) == 2
    assert match["local"]["tokens"] // 64 == match["shared"]["tokens"] // 64


def test_quantity_match_q_zero_is_symmetric() -> None:
    index = BM25Index.build([_evidence("AE1", "visible lead")])

    def token_count(items: list[dict] | tuple) -> int:
        return 81 + len(items)

    match = match_quantity_control(
        [],
        [_evidence("AE1", "visible lead")],
        clause_text="lead",
        bm25=index,
        local_token_count=token_count,
        shared_token_count=token_count,
    )
    assert match["q"] == 0
    assert match["local"]["evidence"] == []
    assert match["shared"]["evidence"] == []
    assert match["no_evidence_reason"] == "NO_EVIDENCE_MATCH"


def test_private_evidence_keeps_only_requested_provenance() -> None:
    row = _candidate_row("A", "B", "C")
    row["hypotheses"]["baseline"]["evidence_bundle"]["evidence"] = [
        {
            "local_id": "E1",
            "groundings": [{"asset_id": "current:image"}],
            "metadata": {"local_id": "E1", "scope": "shape"},
        }
    ]
    row["hypotheses"]["raw"]["evidence_bundle"]["evidence"] = [
        {
            "local_id": "E1",
            "groundings": [{"asset_id": "memory:image"}],
            "metadata": {"local_id": "E1", "scope": "transfer"},
        }
    ]
    row["adjudication"] = {
        "evidence_proposals": [
            {
                "id": "P1",
                "source": "baseline",
                "source_evidence_id": "E1",
                "text": "round package",
                "dimension": "shape",
                "evidence_type": "VISUAL_FACT",
            },
            {
                "id": "P2",
                "source": "raw",
                "source_evidence_id": "E1",
                "text": "round package",
                "dimension": "shape",
                "evidence_type": "VISUAL_FACT",
            },
        ],
        "evidence_fusion_map": {
            "AE1": {
                "canonical_proposal_id": "P2",
                "member_ids": ["P1", "P2"],
            }
        },
    }
    private = source_private_evidence(row, "baseline")
    assert len(private) == 1
    assert private[0]["proposed_by"] == ["baseline"]
    assert private[0]["metadata"]["member_ids"] == ["P1"]
    assert private[0]["metadata"]["groundings"] == [
        {"asset_id": "current:image"}
    ]


def test_private_evidence_collects_groundings_from_each_source_member() -> None:
    row = _candidate_row("A", "B", "C")
    row["hypotheses"]["raw"]["evidence_bundle"]["evidence"] = [
        {
            "local_id": "R1",
            "groundings": [{"asset_id": "current:image"}],
            "metadata": {},
        },
        {
            "local_id": "R2",
            "groundings": [{"asset_id": "memory:image"}],
            "metadata": {},
        },
    ]
    row["adjudication"] = {
        "evidence_proposals": [
            {
                "id": "P1",
                "source": "raw",
                "source_evidence_id": "R1",
                "text": "matching lead layout",
                "dimension": "pin_layout",
                "evidence_type": "VISUAL_FACT",
            },
            {
                "id": "P2",
                "source": "raw",
                "source_evidence_id": "R2",
                "text": "matching lead layout",
                "dimension": "pin_layout",
                "evidence_type": "TRANSFER_RELATION",
            },
        ],
        "evidence_fusion_map": {
            "AE1": {
                "canonical_proposal_id": "P1",
                "member_ids": ["P1", "P2"],
            }
        },
    }
    private = source_private_evidence(row, "raw")
    assert private[0]["metadata"]["groundings"] == [
        {"asset_id": "current:image"},
        {"asset_id": "memory:image"},
    ]


def test_selection_metrics_enforces_accuracy_equals_coverage_minus_regret() -> None:
    rows = [
        {
            "sample_id": "s1",
            "candidate_set": ["A", "B"],
            "final_answer": "A",
            "gold_answer": "A",
        },
        {
            "sample_id": "s2",
            "candidate_set": ["A"],
            "final_answer": "A",
            "gold_answer": "B",
        },
    ]
    metrics = selection_metrics(rows)
    for value in metrics.values():
        assert value["accuracy"] == value["coverage"] - value["regret"]


def test_selection_metrics_rejects_gold_outside_candidate_set() -> None:
    with pytest.raises(ValueError, match="outside Candidate Set"):
        selection_metrics(
            [
                {
                    "sample_id": "s1",
                    "candidate_set": ["B"],
                    "final_answer": "A",
                    "gold_answer": "A",
                }
            ]
        )


def test_bootstrap_draws_are_synchronized_and_reproducible() -> None:
    indices = bootstrap_indices(3, replicates=20, seed=13)
    left = {"a": 1.0, "b": 0.0, "c": 1.0}
    right = {"a": 0.0, "b": 1.0, "c": 0.0}
    delta = aligned_delta(left, right, comparison_id="toy")
    first, first_draws = bootstrap_delta(
        delta,
        replicates=20,
        draw_indices=indices,
    )
    second, second_draws = bootstrap_delta(
        delta,
        replicates=20,
        draw_indices=indices,
    )
    assert first == second
    assert first_draws == second_draws
    assert first["point_delta"] == pytest.approx(1 / 3)


def test_report_renders_quantity_control_summary(tmp_path: Path) -> None:
    e02 = {
        "status": "COMPLETE",
        "by_seed": {
            "13": {
                "local": {"accuracy": 0.75, "selection_regret": 0.05},
                "shared": {"accuracy": 0.76, "selection_regret": 0.04},
            }
        },
        "matching": {
            "pair_count": 10,
            "q_zero_count": 2,
            "item_count_equal": True,
            "same_token_band": True,
        },
    }
    write_report(
        tmp_path,
        registry_status="VALID",
        e02=e02,
        e03=None,
        e06=None,
        e07=None,
    )
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "## E02 Quantity Control" in report
    assert "Shared - Local Regret: -1.00 pp" in report


def test_stable_tie_break_is_order_neutral() -> None:
    answers = ["A", "B", "C"]
    first = min(answers, key=lambda answer: stable_digest("sample", answer))
    second = min(reversed(answers), key=lambda answer: stable_digest("sample", answer))
    assert first == second
