from __future__ import annotations

import base64
import concurrent.futures
import mimetypes
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from sweep_common import parse_answer


def image_content(path: str) -> Dict[str, Any]:
    image = Path(path)
    mime = mimetypes.guess_type(image.name)[0] or "image/png"
    data = base64.b64encode(image.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def format_question(row: Dict[str, Any], response_instruction: str) -> str:
    options = "\n".join(f"{label}. {text}" for label, text in row["options"])
    return f"Question: {row['question']}\nOptions:\n{options}\n\n{response_instruction}"


def user_message(row: Dict[str, Any], instruction: str, response_instruction: str) -> list:
    return [{"role": "user", "content": [image_content(row["image_path"]), {"type": "text", "text": format_question(row, response_instruction) + "\n\n" + instruction}]}]


class Adapter:
    def __init__(self, client: Any):
        self.client = client

    def ask(self, row: Dict[str, Any], instruction: str, stage: str, temperature: float = 0.4, max_tokens: int = 600, response_instruction: str = "Answer with exactly one letter A, B, C, D, or E.") -> Tuple[str, Optional[str]]:
        text = self.client.chat(user_message(row, instruction, response_instruction), temperature, max_tokens, sample_id=row["sample_id"], stage=stage)
        return text, parse_answer(text)


class MoA(Adapter):
    name = "moa"

    def run(self, row: Dict[str, Any]) -> tuple:
        prompt = "Solve independently. Explain visual evidence briefly, rank plausible choices, and finish with ANSWER: <letter>."
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            drafts = [future.result() for future in [pool.submit(self.ask, row, prompt, f"proposer_{i+1}") for i in range(3)]]
        evidence = "\n\n".join(f"Proposer {i+1}: {text}" for i, (text, _) in enumerate(drafts))
        text, answer = self.ask(row, "You are the MoA aggregator. Compare these independent proposals and produce the best answer.\n" + evidence, "aggregator", 0.2, 800)
        return answer, {"proposers": [text for text, _ in drafts], "aggregator": text}


class SelfRefine(Adapter):
    name = "self_refine"

    def run(self, row: Dict[str, Any]) -> tuple:
        answer_contract = "Explain the decisive visual evidence briefly. End with ANSWER: <letter>."
        critique_contract = "Return critique only; do not state or select a final answer."
        text, answer = self.ask(row, "Generate an initial answer using visual evidence.", "initial", response_instruction=answer_contract)
        history = [{"stage": "initial", "text": text}]
        for iteration in range(2):
            number = iteration + 1
            feedback, _ = self.ask(row, f"Critique this proposed answer for visual or option-mapping errors. Do not choose a new answer.\n{text}", f"feedback_{number}", 0.3, 700, critique_contract)
            refined, answer = self.ask(row, f"Produce a revised explanation grounded in visual evidence using the critique.\nDraft:\n{text}\nCritique:\n{feedback}", f"refine_{number}", 0.2, 700, answer_contract)
            history.extend([{"stage": f"feedback_{number}", "text": feedback}, {"stage": f"refine_{number}", "text": refined}])
            text = refined
        return answer, {"steps": history}


ADAPTERS = {"moa": MoA, "self_refine": SelfRefine}
