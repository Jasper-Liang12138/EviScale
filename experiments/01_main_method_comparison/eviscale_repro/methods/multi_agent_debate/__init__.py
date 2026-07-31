from __future__ import annotations

from typing import Any

from eviscale_repro.common.parsing import parse_answer
from eviscale_repro.methods.base import MethodResult, options_text
from eviscale_repro.methods.sampled_voting import derived_seed, plurality


class MultiAgentDebate:
    method_id = "multi_agent_debate"

    @staticmethod
    def _initial_prompt(sample) -> str:
        options = ", ".join(
            line.replace(". ", ") ", 1) for line in options_text(sample).splitlines()
        )
        return (
            "Can you answer the following visual multiple-choice question as accurately "
            f"as possible? {sample.question} Options: {options} Explain your answer, "
            "putting the answer in the form (X) at the end of your response."
        )

    @staticmethod
    def _peer_prompt(other_responses: list[str]) -> str:
        peers = "\n\n".join(
            f"Peer solution {index}:\n```\n{response}\n```"
            for index, response in enumerate(other_responses, 1)
        )
        return (
            "Review the other agents' proposed solutions below. Treat them as advice, "
            "check their visual evidence and reasoning against your own solution, and "
            "then provide an updated answer. End your response with the selected option "
            f"in the form (X).\n\n{peers}"
        )

    def _trial(self, sample, client, *, seed: int, trial_index: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        model_id = str(getattr(client, "model", "unknown-model"))
        contexts = [[{"role": "user", "content": self._initial_prompt(sample)}] for _ in range(3)]
        traces: list[dict[str, Any]] = []
        final_answers: list[str | None] = []
        round_rows: list[dict[str, Any]] = []
        previous = ["", "", ""]
        for round_number in (1, 2):
            current: list[str] = []
            answers: list[str | None] = []
            for agent_index in range(3):
                if round_number == 2:
                    contexts[agent_index].append({
                        "role": "user",
                        "content": self._peer_prompt([text for index, text in enumerate(previous) if index != agent_index]),
                    })
                stage = f"trial_{trial_index + 1}_round_{round_number}_agent_{agent_index + 1}"
                api_seed = derived_seed(
                    f"mad|{seed}|{model_id}|{sample.sample_id}|trial={trial_index}|round={round_number}|agent={agent_index}"
                )
                generation = client.generate(
                    messages=contexts[agent_index],
                    image_path=sample.image_path,
                    temperature=0.7,
                    top_p=None,
                    max_tokens=None,
                    seed=api_seed,
                    stage=stage,
                )
                answer = parse_answer(generation.text, sample.option_count) if round_number == 2 else None
                call = generation.trace(stage)
                call.update({"trial_index": trial_index, "round": round_number, "agent_index": agent_index, "api_seed": api_seed, "parse_ok": answer is not None if round_number == 2 else True, "parsed_answer": answer})
                traces.append(call)
                contexts[agent_index].append({"role": "assistant", "content": generation.text})
                current.append(generation.text)
                answers.append(answer)
            previous = current
            round_rows.append({"round": round_number, "answers": answers})
            if round_number == 2:
                final_answers = answers
        trial_answer, counts, winners = plurality(
            final_answers,
            tie_key=f"mad|{seed}|{model_id}|{sample.sample_id}|tie|trial_{trial_index}",
        )
        return {
            "trial_index": trial_index,
            "rounds": round_rows,
            "agent_answers": final_answers,
            "vote_counts": counts,
            "tie_winners": list(winners) if len(winners) > 1 else [],
            "debate_answer": trial_answer,
        }, traces

    def run(self, sample, client, *, seed: int) -> MethodResult:
        trials: list[dict[str, Any]] = []
        calls: list[dict[str, Any]] = []
        for trial_index in range(5):
            trial, trial_calls = self._trial(sample, client, seed=seed, trial_index=trial_index)
            trials.append(trial)
            calls.extend(trial_calls)
        model_id = str(getattr(client, "model", "unknown-model"))
        prediction, vote_counts, winners = plurality(
            [trial["debate_answer"] for trial in trials],
            tie_key=f"mad|{seed}|{model_id}|{sample.sample_id}|tie|outer_5_trials",
        )
        return MethodResult(
            prediction=prediction,
            parse_ok=prediction is not None,
            calls=tuple(calls),
            details={
                "protocol": "three_agents_two_rounds_five_trials",
                "trials": trials,
                "vote_counts": vote_counts,
                "tie_winners": list(winners) if len(winners) > 1 else [],
            },
        )
