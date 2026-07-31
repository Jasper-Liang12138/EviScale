from __future__ import annotations

import json
from collections import Counter
from typing import Any

from eviscale_repro.common.parsing import parse_answer
from eviscale_repro.methods.base import (
    MethodResult,
    option_labels,
    options_text,
)


def _ranking(text: str, labels: tuple[str, ...]) -> tuple[str, ...] | None:
    try:
        payload = json.loads(str(text).strip())
        values = payload.get("ranking")
    except (AttributeError, json.JSONDecodeError, TypeError):
        return None
    if not isinstance(values, list):
        return None
    normalized = tuple(str(value).strip().upper() for value in values)
    if len(normalized) != len(labels) or set(normalized) != set(labels):
        return None
    return normalized


def _mrrv(ballots: list[tuple[str, ...]]) -> str | None:
    if not ballots:
        return None
    scores: Counter[str] = Counter()
    for ballot in ballots:
        for rank, option in enumerate(ballot, start=1):
            scores[option] += 1 / rank
    return scores.most_common(1)[0][0]


class RankedVotingSC:
    method_id = "ranked_voting_sc"

    @staticmethod
    def _prompt(sample) -> str:
        labels = option_labels(sample)
        return (
            "Inspect the PCB image and solve the multiple-choice question. Rank every "
            "provided option from most likely correct to least likely correct.\n\n"
            f"Question:\n{sample.question}\n\nOptions:\n{options_text(sample)}\n\n"
            f"The complete ranking must contain each of these labels exactly once: "
            f"{', '.join(labels)}. Do not add any other label. Return JSON only, "
            'for example: {"ranking":["B","A","D","C"]}. '
            "The first label is your answer."
        )

    def run(self, sample, client, *, seed: int) -> MethodResult:
        labels = option_labels(sample)
        calls: list[dict[str, Any]] = []
        ballots: list[tuple[str, ...]] = []
        for index in range(8):
            stage = f"ballot_{index + 1}"
            generation = client.generate(
                messages=[{"role": "user", "content": self._prompt(sample)}],
                image_path=sample.image_path,
                temperature=0.7,
                top_p=0.9,
                max_tokens=256,
                seed=seed + index,
                stage=stage,
            )
            parsed = _ranking(generation.text, labels)
            call = generation.trace(stage)
            call.update(
                {
                    "parse_ok": parsed is not None,
                    "parsed_ranking": list(parsed or ()),
                }
            )
            calls.append(call)
            if parsed is not None:
                ballots.append(parsed)
        prediction = _mrrv(ballots)
        return MethodResult(
            prediction=prediction,
            parse_ok=prediction is not None,
            calls=tuple(calls),
            details={
                "primary": "mrrv",
                "valid_ballots": [list(row) for row in ballots],
                "invalid_ballots": 8 - len(ballots),
            },
            auxiliary_predictions={
                "first_valid_ballot": (
                    parse_answer(ballots[0][0], len(labels)) if ballots else None
                )
            },
        )
