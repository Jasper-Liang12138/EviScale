from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from eviscale.evidence_fusion import EvidenceProposal


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_evidence_duplication_fusion.py"
)
SPEC = importlib.util.spec_from_file_location("evidence_duplication_fusion", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def proposal(identifier: str, text: str) -> EvidenceProposal:
    return EvidenceProposal(
        proposal_id=identifier,
        text=text,
        dimension="shape",
        source="baseline",
        source_evidence_id=identifier,
    )


def test_duplicate_proposals_preserves_content_and_assigns_unique_ids() -> None:
    original = [proposal("p1", "The body is rectangular.")]

    duplicated = MODULE.duplicate_proposals(original, factor=4)

    assert len(duplicated) == 4
    assert {row.text for row in duplicated} == {"The body is rectangular."}
    assert len({row.proposal_id for row in duplicated}) == 4
    assert [row.metadata["duplication_index"] for row in duplicated] == [0, 1, 2, 3]


@pytest.mark.parametrize("factor", [0, 3, 5])
def test_duplicate_proposals_accepts_only_paper_factors(factor: int) -> None:
    with pytest.raises(ValueError, match="duplication factor"):
        MODULE.duplicate_proposals([proposal("p1", "x")], factor=factor)


def test_no_fusion_keeps_every_duplicate_as_atomic_evidence() -> None:
    proposals = MODULE.duplicate_proposals(
        [
            proposal("p1", "The body is rectangular."),
            proposal("p2", "Four pads are visible."),
        ],
        factor=2,
    )

    result = MODULE.apply_condition_fusion(
        sample_id="sample-1",
        proposals=proposals,
        fusion_enabled=False,
        merge_payload=None,
    )

    assert len(result.evidence) == 4
    assert result.diagnostics["condition"] == "no_fusion"
    assert result.diagnostics["duplication_factor"] == 2


def test_fusion_uses_only_the_supplied_equivalence_plan() -> None:
    proposals = MODULE.duplicate_proposals(
        [proposal("p1", "The body is rectangular.")],
        factor=4,
    )
    merge_payload = {
        "merge_groups": [
            {"member_ids": [row.proposal_id for row in proposals]}
        ]
    }

    result = MODULE.apply_condition_fusion(
        sample_id="sample-1",
        proposals=proposals,
        fusion_enabled=True,
        merge_payload=merge_payload,
    )

    assert len(result.evidence) == 1
    assert result.evidence[0].text == "The body is rectangular."
    assert result.diagnostics["condition"] == "fusion"


def test_summary_reports_forced_choice_accuracy_and_selection_regret() -> None:
    rows = [
        {
            "sample_id": "s1",
            "gold": "A",
            "prediction": "A",
            "candidate_answers": ["A", "B"],
            "forced_choice_used": True,
        },
        {
            "sample_id": "s2",
            "gold": "B",
            "prediction": "A",
            "candidate_answers": ["A", "B"],
            "forced_choice_used": False,
        },
        {
            "sample_id": "s3",
            "gold": "C",
            "prediction": "A",
            "candidate_answers": ["A", "B"],
            "forced_choice_used": True,
        },
    ]

    summary = MODULE.summarize_condition_rows(rows)

    assert summary["sample_count"] == 3
    assert summary["forced_choice_rate"] == pytest.approx(2 / 3)
    assert summary["accuracy"] == pytest.approx(1 / 3)
    assert summary["candidate_coverage"] == pytest.approx(2 / 3)
    assert summary["selection_regret"] == pytest.approx(1 / 3)
