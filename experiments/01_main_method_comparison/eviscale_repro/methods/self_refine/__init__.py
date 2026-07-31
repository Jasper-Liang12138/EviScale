from __future__ import annotations

import json
from typing import Any

from eviscale_repro.common.parsing import parse_answer
from eviscale_repro.methods.base import MethodResult, option_labels, options_text


class SelfRefine:
    method_id = "self_refine"

    @staticmethod
    def _question(sample, response_instruction: str) -> str:
        return (
            f"Question: {sample.question}\nOptions:\n{options_text(sample)}\n\n"
            f"{response_instruction}"
        )

    def _ask(
        self,
        sample,
        client,
        *,
        instruction: str,
        response_instruction: str,
        stage: str,
        temperature: float,
        max_tokens: int,
        seed: int,
        response_format: dict[str, Any] | None = None,
    ):
        return client.generate(
            messages=[
                {
                    "role": "user",
                    "content": self._question(sample, response_instruction)
                    + "\n\n"
                    + instruction,
                }
            ],
            image_path=sample.image_path,
            temperature=temperature,
            top_p=1.0,
            max_tokens=max_tokens,
            seed=seed,
            stage=stage,
            response_format=response_format,
        )

    def run(self, sample, client, *, seed: int) -> MethodResult:
        answer_contract = (
            "Explain the decisive visual evidence briefly. End with ANSWER: <letter>."
        )
        critique_contract = "Return critique only; do not state or select a final answer."
        calls: list[dict[str, Any]] = []
        history: list[dict[str, str]] = []
        generation = self._ask(
            sample,
            client,
            instruction="Generate an initial answer using visual evidence.",
            response_instruction=answer_contract,
            stage="initial",
            temperature=0.4,
            max_tokens=600,
            seed=seed,
        )
        text = generation.text
        answer = parse_answer(text, sample.option_count)
        calls.append(generation.trace("initial"))
        history.append({"stage": "initial", "text": text})
        call_seed = seed + 1
        for iteration in range(1, 3):
            feedback = self._ask(
                sample,
                client,
                instruction=(
                    "Critique this proposed answer for visual or option-mapping errors. "
                    "Do not choose a new answer.\n" + text
                ),
                response_instruction=critique_contract,
                stage=f"feedback_{iteration}",
                temperature=0.3,
                max_tokens=700,
                seed=call_seed,
            )
            call_seed += 1
            calls.append(feedback.trace(f"feedback_{iteration}"))
            history.append({"stage": f"feedback_{iteration}", "text": feedback.text})
            refined = self._ask(
                sample,
                client,
                instruction=(
                    "Produce a revised explanation grounded in visual evidence using "
                    f"the critique.\nDraft:\n{text}\nCritique:\n{feedback.text}"
                ),
                response_instruction=answer_contract,
                stage=f"refine_{iteration}",
                temperature=0.2,
                max_tokens=700,
                seed=call_seed,
            )
            call_seed += 1
            text = refined.text
            answer = parse_answer(text, sample.option_count)
            calls.append(refined.trace(f"refine_{iteration}"))
            history.append({"stage": f"refine_{iteration}", "text": text})
        if answer is None:
            labels = option_labels(sample)
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "final_answer",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "answer": {"type": "string", "enum": list(labels)}
                        },
                        "required": ["answer"],
                        "additionalProperties": False,
                    },
                },
            }
            repair = self._ask(
                sample,
                client,
                instruction=(
                    "The prior draft ended before a parseable answer marker. Recover its "
                    "intended option. Do not add reasoning or reconsider the task.\n"
                    f"Prior draft tail:\n{text[-2000:]}"
                ),
                response_instruction="Return only the requested JSON object.",
                stage="answer_repair",
                temperature=0.0,
                max_tokens=64,
                seed=call_seed,
                response_format=response_format,
            )
            calls.append(repair.trace("answer_repair"))
            history.append({"stage": "answer_repair", "text": repair.text})
            try:
                candidate = str(json.loads(repair.text).get("answer") or "").upper()
            except (AttributeError, json.JSONDecodeError, TypeError, ValueError):
                candidate = ""
            answer = candidate if candidate in labels else parse_answer(
                repair.text, sample.option_count
            )
        return MethodResult(
            prediction=answer,
            parse_ok=answer is not None,
            calls=tuple(calls),
            details={"steps": history},
        )
