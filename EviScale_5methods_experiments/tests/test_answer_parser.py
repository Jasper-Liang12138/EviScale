from __future__ import annotations

import pytest

from eviscale_repro.common.parsing import parse_answer


@pytest.mark.parametrize(
    ("text", "option_count", "expected"),
    [
        ("A", 4, "A"),
        ("Answer: B", 4, "B"),
        ("The final answer is (C).", 5, "C"),
        ('{"answer": "D"}', 5, "D"),
        ("After checking the image, FINAL: E", 5, "E"),
        ("Reasoning mentions A and B. Final answer: C", 5, "C"),
    ],
)
def test_parse_answer_accepts_frozen_terminal_formats(
    text: str,
    option_count: int,
    expected: str,
) -> None:
    assert parse_answer(text, option_count) == expected


@pytest.mark.parametrize(
    ("text", "option_count"),
    [
        ("", 4),
        ("A or B", 4),
        ("Final answer: E", 4),
        ("No option can be determined.", 5),
        ('{"answer": "Z"}', 5),
    ],
)
def test_parse_answer_rejects_missing_ambiguous_or_out_of_range_answers(
    text: str,
    option_count: int,
) -> None:
    assert parse_answer(text, option_count) is None
