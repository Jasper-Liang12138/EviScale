from __future__ import annotations

import json
from typing import Any

from eviscale_repro.methods.base import MethodResult, option_labels, options_text


SYSTEM = (
    "You are a careful visual PCB question-answering reasoner. Use only the "
    "supplied image, question, and answer options. Return exactly one JSON "
    "object with the requested keys. Do not use markdown or add trailing text."
)
BRANCHES = (
    (
        "candidate_1",
        "Observation-first: first inventory visible geometry, package body, pins, "
        "pads, notches, orientation, and layout. Then map that evidence to the options.",
    ),
    (
        "candidate_2",
        "Option-elimination: test every option against the image, state a concrete "
        "exclusion reason for rejected options, and verify option-label mapping.",
    ),
    (
        "candidate_3",
        "Skeptical check: actively search for visual misreads, package confusions, "
        "and semantic mismatches. Explicitly test any None-of-the-above option.",
    ),
)


def _object(text: str, required: set[str]) -> dict[str, Any] | None:
    try:
        value = json.loads(str(text).strip())
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(value, dict) or not required.issubset(value):
        return None
    return value


class GraphOfThoughts:
    method_id = "graph_of_thoughts"

    @staticmethod
    def _candidate_prompt(sample, instruction: str) -> str:
        return (
            f"{instruction}\nQuestion:\n{sample.question}\n\nOptions:\n"
            f"{options_text(sample)}\n\nInspect the original image and choose exactly "
            "one listed label. Return this schema:\n"
            '{"answer":"A","visual_evidence":["..."],"reasoning":"...",'
            '"eliminated_options":["B","C"],"confidence":0.0}'
        )

    @staticmethod
    def _score_prompt(sample, candidate_id: str, candidate: dict[str, Any]) -> str:
        return (
            f"Question:\n{sample.question}\n\nOptions:\n{options_text(sample)}\n\n"
            f"Candidate {candidate_id} to audit:\n"
            f"{json.dumps(candidate, ensure_ascii=False, sort_keys=True)}\n\n"
            "Reinspect the original image independently. Score visual and semantic "
            "support from 0 to 100; do not use any gold answer. Return:\n"
            '{"score":0,"supported_answer":"A","visual_support":"...",'
            '"contradictions":["..."],"reason":"..."}'
        )

    @staticmethod
    def _aggregate_prompt(
        sample,
        top: list[tuple[str, dict[str, Any], dict[str, Any]]],
    ) -> str:
        compact = [
            {"candidate_id": item[0], "candidate": item[1], "score_audit": item[2]}
            for item in top
        ]
        return (
            f"Question:\n{sample.question}\n\nOptions:\n{options_text(sample)}\n\n"
            "Top two candidate analyses and independent audits:\n"
            f"{json.dumps(compact, ensure_ascii=False, sort_keys=True)}\n\n"
            "Reinspect the original image, reconcile disagreements, and choose "
            "exactly one listed option label. Return:\n"
            '{"answer":"A","selected_candidate_ids":["candidate_1","candidate_3"],'
            '"visual_evidence":["..."],"reasoning":"..."}'
        )

    def run(self, sample, client, *, seed: int) -> MethodResult:
        labels = set(option_labels(sample))
        calls: list[dict[str, Any]] = []
        candidates: list[tuple[str, dict[str, Any]]] = []
        candidate_required = {
            "answer",
            "visual_evidence",
            "reasoning",
            "eliminated_options",
            "confidence",
        }
        for index, (candidate_id, instruction) in enumerate(BRANCHES):
            generation = client.generate(
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {
                        "role": "user",
                        "content": self._candidate_prompt(sample, instruction),
                    },
                ],
                image_path=sample.image_path,
                temperature=0.0,
                top_p=1.0,
                max_tokens=1200,
                seed=seed,
                stage=candidate_id,
            )
            payload = _object(generation.text, candidate_required)
            valid = payload is not None and str(payload.get("answer")).upper() in labels
            calls.append(
                {
                    **generation.trace(candidate_id),
                    "parse_ok": valid,
                    "candidate_id": candidate_id,
                }
            )
            candidates.append((candidate_id, payload or {}))

        scored: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        score_required = {
            "score",
            "supported_answer",
            "visual_support",
            "contradictions",
            "reason",
        }
        for candidate_id, candidate in candidates:
            stage = f"score_{candidate_id}"
            generation = client.generate(
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {
                        "role": "user",
                        "content": self._score_prompt(sample, candidate_id, candidate),
                    },
                ],
                image_path=sample.image_path,
                temperature=0.0,
                top_p=1.0,
                max_tokens=1000,
                seed=seed,
                stage=stage,
            )
            payload = _object(generation.text, score_required) or {}
            try:
                score = float(payload.get("score"))
            except (TypeError, ValueError):
                score = -1.0
            valid = (
                0.0 <= score <= 100.0
                and str(payload.get("supported_answer")).upper() in labels
            )
            payload["score"] = score if valid else -1.0
            calls.append(
                {
                    **generation.trace(stage),
                    "parse_ok": valid,
                    "candidate_id": candidate_id,
                }
            )
            scored.append((candidate_id, candidate, payload))
        scored.sort(key=lambda row: (-float(row[2].get("score", -1.0)), row[0]))
        top = scored[:2]
        generation = client.generate(
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": self._aggregate_prompt(sample, top)},
            ],
            image_path=sample.image_path,
            temperature=0.0,
            top_p=1.0,
            max_tokens=1200,
            seed=seed,
            stage="aggregate",
        )
        aggregate = _object(
            generation.text,
            {"answer", "selected_candidate_ids", "visual_evidence", "reasoning"},
        )
        answer = str((aggregate or {}).get("answer") or "").upper()
        parse_ok = aggregate is not None and answer in labels
        calls.append({**generation.trace("aggregate"), "parse_ok": parse_ok})
        return MethodResult(
            prediction=answer if parse_ok else None,
            parse_ok=parse_ok,
            calls=tuple(calls),
            details={
                "candidates": [
                    {"candidate_id": row[0], "candidate": row[1], "score": row[2]}
                    for row in scored
                ],
                "aggregate": aggregate or {},
            },
        )
