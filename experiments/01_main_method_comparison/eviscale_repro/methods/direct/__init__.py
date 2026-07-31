from __future__ import annotations

from typing import Any

from eviscale_repro.common.parsing import parse_answer
from eviscale_repro.methods.base import MethodResult, options_text
from eviscale_repro.methods.sampled_voting import derived_seed, plurality


class Direct:
    method_id = "direct"

    @staticmethod
    def _prompt(sample) -> str:
        return (
            "Answer this visual multiple-choice question directly. Do not provide "
            "reasoning or explanation. Return exactly `The answer is X.` where X is "
            "one listed option letter.\n\n"
            f"Question: {sample.question}\nOptions:\n{options_text(sample)}"
        )

    def run(self, sample, client, *, seed: int) -> MethodResult:
        model_id = str(getattr(client, "model", "unknown-model"))
        calls: list[dict[str, Any]] = []
        answers: list[str | None] = []
        for path_index in range(5):
            stage = f"direct_path_{path_index + 1}"
            api_seed = derived_seed(
                f"direct|{seed}|{model_id}|{sample.sample_id}|path={path_index}"
            )
            generation = client.generate(
                messages=[{"role": "user", "content": self._prompt(sample)}],
                image_path=sample.image_path,
                temperature=0.7,
                top_p=None,
                max_tokens=None,
                seed=api_seed,
                stage=stage,
            )
            answer = parse_answer(generation.text, sample.option_count)
            call = generation.trace(stage)
            call.update({"path_index": path_index, "api_seed": api_seed, "parse_ok": answer is not None, "parsed_answer": answer})
            calls.append(call)
            answers.append(answer)
        prediction, vote_counts, winners = plurality(
            answers,
            tie_key=f"direct|{seed}|{model_id}|{sample.sample_id}|tie",
        )
        return MethodResult(
            prediction=prediction,
            parse_ok=prediction is not None,
            calls=tuple(calls),
            details={
                "protocol": "five_independent_direct_answers",
                "answers": answers,
                "vote_counts": vote_counts,
                "tie_winners": list(winners) if len(winners) > 1 else [],
                "tie_resolution": "deterministic_seed" if len(winners) > 1 else "not_applicable",
            },
        )
