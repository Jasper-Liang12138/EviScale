from __future__ import annotations

import random
from collections import Counter
from typing import Any

from eviscale_repro.common.parsing import parse_answer
from eviscale_repro.methods.base import (
    MethodResult,
    option_labels,
    options_text,
)


def _majority(
    answers: list[str | None],
    labels: tuple[str, ...],
    rng: random.Random,
) -> str | None:
    counts = Counter(answer for answer in answers if answer in labels)
    if not counts:
        return None
    maximum = max(counts.values())
    winners = sorted(answer for answer, count in counts.items() if count == maximum)
    return rng.choice(winners)


class DebateOrVote:
    method_id = "debate_or_vote"

    @staticmethod
    def _initial_prompt(sample) -> str:
        return (
            "Independently inspect the PCB image and answer the multiple-choice "
            "question. Explain the decisive visual evidence briefly.\n\n"
            f"Question:\n{sample.question}\n\nOptions:\n{options_text(sample)}\n\n"
            f"Your answer must be one of: {', '.join(option_labels(sample))}. "
            'Return JSON only as {"answer":"B","rationale":"brief image-grounded reason"}.'
        )

    @staticmethod
    def _revision_prompt(sample, agent_index: int, responses: list[str]) -> str:
        peers = [
            response for index, response in enumerate(responses) if index != agent_index
        ]
        peer_text = "\n\n".join(
            f"Other agent {index + 1}:\n{response}"
            for index, response in enumerate(peers)
        )
        return (
            "These are the recent opinions from other agents:\n"
            f"{peer_text}\n\nYour most recent opinion:\n{responses[agent_index]}\n\n"
            "Use these opinions carefully as additional advice. Reinspect the PCB "
            "image and revise your answer when warranted.\n\n"
            f"Question:\n{sample.question}\n\nOptions:\n{options_text(sample)}\n\n"
            f"Your answer must be one of: {', '.join(option_labels(sample))}. "
            'Return JSON only as {"answer":"B","rationale":"brief image-grounded reason"}.'
        )

    def run(self, sample, client, *, seed: int) -> MethodResult:
        rng = random.Random(seed)
        labels = option_labels(sample)
        calls: list[dict[str, Any]] = []
        rounds: dict[str, Any] = {}
        previous: list[str] | None = None
        vote_answer: str | None = None
        final_answer: str | None = None
        for round_index in range(6):
            raw: list[str] = []
            answers: list[str | None] = []
            for agent_index in range(5):
                stage = (
                    f"initial_agent_{agent_index + 1}"
                    if round_index == 0
                    else f"debate_round_{round_index}_agent_{agent_index + 1}"
                )
                prompt = (
                    self._initial_prompt(sample)
                    if previous is None
                    else self._revision_prompt(sample, agent_index, previous)
                )
                generation = client.generate(
                    messages=[{"role": "user", "content": prompt}],
                    image_path=sample.image_path,
                    temperature=1.0,
                    top_p=0.9,
                    max_tokens=384,
                    seed=seed + round_index * 5 + agent_index,
                    stage=stage,
                )
                answer = parse_answer(generation.text, sample.option_count)
                call = generation.trace(stage)
                call.update(
                    {
                        "round": round_index,
                        "agent": agent_index,
                        "parse_ok": answer is not None,
                        "parsed_answer": answer,
                    }
                )
                calls.append(call)
                raw.append(generation.text)
                answers.append(answer)
            final_answer = _majority(answers, labels, rng)
            if round_index == 0:
                vote_answer = final_answer
            rounds[str(round_index)] = {
                "answers": answers,
                "majority_answer": final_answer,
                "invalid_answers": sum(answer is None for answer in answers),
            }
            previous = raw
        return MethodResult(
            prediction=final_answer,
            parse_ok=final_answer is not None,
            calls=tuple(calls),
            details={"rounds": rounds, "primary": "debate"},
            auxiliary_predictions={"vote": vote_answer, "debate": final_answer},
        )
