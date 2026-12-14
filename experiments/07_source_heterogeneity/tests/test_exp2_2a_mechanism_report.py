from __future__ import annotations

import pytest

from scripts.analysis.report_exp2_2a_mechanism import (
    SEEDS,
    _outcome,
    holm_adjust,
    metrics_for_rows,
    paired_permutation_p_values,
    percentile,
)


def test_default_seed_set_is_backward_compatible() -> None:
    assert SEEDS == (13, 37, 71, 101, 131)


def test_outcome_metrics_ignore_abstain_for_answer_diversity() -> None:
    row = _outcome(
        {"D1": "A", "D2": "B", "D3": None},
        ("D1", "D2", "D3"),
        "A",
    )

    assert row["correct"] == (1, 0, 0)
    assert row["coverage"] == 1
    assert row["unique_correct"] == 1
    assert row["disagreement"] == 1
    assert row["unique_answer_count"] == 2
    assert row["diversity"] == 0.5


def test_ecg_uses_mean_and_best_slot_accuracy() -> None:
    rows = [
        _outcome({"D1": "A", "D2": "B", "D3": "B"}, ("D1", "D2", "D3"), "A"),
        _outcome({"D1": "A", "D2": "A", "D3": "B"}, ("D1", "D2", "D3"), "A"),
        _outcome({"D1": "B", "D2": "B", "D3": "A"}, ("D1", "D2", "D3"), "A"),
        _outcome({"D1": "B", "D2": "B", "D3": "B"}, ("D1", "D2", "D3"), "A"),
    ]

    metrics = metrics_for_rows(rows)

    assert metrics["candidate_coverage"] == pytest.approx(0.75)
    assert metrics["slot_accuracy"] == pytest.approx([0.5, 0.25, 0.25])
    assert metrics["mean_slot_accuracy"] == pytest.approx(1 / 3)
    assert metrics["best_slot_accuracy"] == pytest.approx(0.5)
    assert metrics["ecg_mean"] == pytest.approx(0.75 - 1 / 3)
    assert metrics["ecg_best"] == pytest.approx(0.25)


def test_holm_adjustment_is_monotonic() -> None:
    adjusted = holm_adjust({"a": 0.01, "b": 0.04})

    assert adjusted == pytest.approx({"a": 0.02, "b": 0.04})


def test_percentile_interpolates() -> None:
    assert percentile([0.0, 1.0], 0.25) == pytest.approx(0.25)


def test_paired_permutation_returns_bounded_values() -> None:
    slots = ("S1", "S2", "S3")
    eviscale_rows = [
        _outcome(
            {
                "S1": "A" if index % 2 == 0 else "B",
                "S2": "A" if index % 3 == 0 else "B",
                "S3": "A" if index % 5 == 0 else "B",
            },
            slots,
            "A",
        )
        for index in range(100)
    ]
    control_rows = [
        _outcome(
            {
                "S1": "A" if index % 4 == 0 else "B",
                "S2": "A" if index % 6 == 0 else "B",
                "S3": "A" if index % 7 == 0 else "B",
            },
            slots,
            "A",
        )
        for index in range(100)
    ]
    data = {
        "aha_sources": {seed: eviscale_rows for seed in SEEDS},
        "direct_repeat": {seed: control_rows for seed in SEEDS},
        "prompt_diverse": {seed: control_rows for seed in SEEDS},
    }

    values = paired_permutation_p_values(data, iterations=20, random_seed=13)

    assert set(values) == {"direct_repeat", "prompt_diverse"}
    assert all(
        0 < p_value <= 1
        for method_values in values.values()
        for p_value in method_values.values()
    )
