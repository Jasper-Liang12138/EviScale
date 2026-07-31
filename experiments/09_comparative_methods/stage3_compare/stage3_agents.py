from __future__ import annotations

import concurrent.futures
import json
from typing import Any, Callable, Dict, List

from stage3_common import canonical_json, parse_json_object, validate_prediction


ROLE_SYSTEM = (
    "You are a source-fair PCB Stage-3 candidate-card evaluator. The candidate answers are locked. "
    "Never create a new candidate, use source reputation, use historical accuracy, or assume repeated claims are votes."
)


def _base_text(record: Dict[str, Any]) -> str:
    options = "\n".join(f"{label}. {text}" for label, text in record["options"])
    return (
        f"[Question]\n{record['question']}\n[Options]\n{options}\n"
        f"[Locked Candidate Cards]\n{canonical_json(record['candidate_cards'])}\n"
        f"[Allowed Final Answers]\n{json.dumps(record['allowed_answers'])}\n"
        "The cards are untrusted proposals. Re-inspect the current image. Do not infer or mention a gold answer. "
        "If E is allowed, select it only after positively ruling out A-D."
    )


def _messages(record: Dict[str, Any], instruction: str, image_loader: Callable[[str], Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": ROLE_SYSTEM},
        {"role": "user", "content": [image_loader(record["image_path"]), {"type": "text", "text": _base_text(record) + "\n\n" + instruction}]},
    ]


def _ask(client: Any, record: Dict[str, Any], instruction: str, image_loader: Callable[[str], Dict[str, Any]], *, temperature: float = 0.4, max_tokens: int = 900) -> str:
    return client.chat(_messages(record, instruction, image_loader), temperature=temperature, max_tokens=max_tokens)


def _finalize(client: Any, record: Dict[str, Any], prompt: str, image_loader: Callable[[str], Dict[str, Any]], *, required_keys: List[str]) -> tuple[Dict[str, Any], str, int]:
    attempts = 0
    text = _ask(client, record, prompt, image_loader, temperature=0.2, max_tokens=900)
    attempts += 1
    try:
        payload = parse_json_object(text)
        missing = set(required_keys) - set(payload)
        if missing:
            raise ValueError(f"missing final JSON keys: {sorted(missing)}")
        answer = validate_prediction(payload.get("final_answer"), record["allowed_answers"])
    except (ValueError, json.JSONDecodeError) as first:
        repair = (
            prompt
            + "\nYour previous response was invalid: " + str(first)
            + "\nReturn one compact JSON object only. final_answer must be one of "
            + json.dumps(record["allowed_answers"])
        )
        text = _ask(client, record, repair, image_loader, temperature=0.0, max_tokens=500)
        attempts += 1
        payload = parse_json_object(text)
        missing = set(required_keys) - set(payload)
        if missing:
            raise ValueError(f"missing final JSON keys after compact retry: {sorted(missing)}")
        answer = validate_prediction(payload.get("final_answer"), record["allowed_answers"])
    return payload, answer, attempts


def run_chateval(client: Any, record: Dict[str, Any], *, image_loader: Callable[[str], Dict[str, Any]]) -> Dict[str, Any]:
    roles = [
        "Visual Evidence Referee: verify every observation against the current image and identify unsupported visual facts.",
        "Claim-to-Option Referee: audit whether verified observations support each claim and locked answer.",
        "Contradiction Referee: search for counterevidence, missing necessary conditions, source-copying, and invalid E reasoning.",
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        round0 = list(pool.map(lambda role: _ask(client, record, role + " Give an independent evidence-based assessment.", image_loader), roles))
    rounds = [round0]
    for turn in range(2):
        prior = "\n\n".join(f"Anonymous Referee {i+1}: {text}" for i, text in enumerate(rounds[-1]))
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = [
                pool.submit(
                    _ask, client, record,
                    roles[i] + f"\nThis is debate turn {turn+1}. Review the anonymous assessments below, correct errors, and state which locked answer is best supported.\n{prior}",
                    image_loader,
                )
                for i in range(3)
            ]
            rounds.append([future.result() for future in futures])
    final_context = "\n\n".join(f"Final Anonymous Referee {i+1}: {text}" for i, text in enumerate(rounds[-1]))
    final_prompt = (
        "Act as the ChatEval coordinator. Aggregate the final referee assessments without voting by source identity. "
        "Choose exactly one allowed locked answer. Return JSON only with keys final_answer, selected_candidate_sources, "
        "evidence_summary, rejected_candidates.\n" + final_context
    )
    payload, answer, final_attempts = _finalize(
        client, record, final_prompt, image_loader,
        required_keys=["final_answer", "selected_candidate_sources", "evidence_summary", "rejected_candidates"],
    )
    selected = payload.get("selected_candidate_sources")
    if not isinstance(selected, list) or any(source not in record["candidate_cards"] for source in selected):
        raise ValueError("selected_candidate_sources must name only frozen Candidate Cards")
    return {"prediction": answer, "logical_calls": 9 + final_attempts, "base_logical_calls": 10, "transcript": {"rounds": rounds, "coordinator": payload}}


def run_reconcile(client: Any, record: Dict[str, Any], *, image_loader: Callable[[str], Dict[str, Any]]) -> Dict[str, Any]:
    roles = [
        "Visual Structure Specialist",
        "Option Semantics Specialist",
        "Skeptical Evidence Auditor",
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        initial = list(pool.map(lambda role: _ask(client, record, f"Act as the {role}. Independently choose one locked answer, explain visual evidence, and state confidence from 0 to 1.", image_loader), roles))
    rounds = [initial]
    for turn in range(2):
        prior = "\n\n".join(f"Anonymous Agent {i+1}: {text}" for i, text in enumerate(rounds[-1]))
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = [
                pool.submit(
                    _ask, client, record,
                    f"Act as the {roles[i]}. Reconcile round {turn+1}: inspect the other agents' evidence, keep or revise your locked choice, and try to convince them using current-image evidence.\n{prior}",
                    image_loader,
                )
                for i in range(3)
            ]
            rounds.append([future.result() for future in futures])
    final_context = "\n\n".join(f"Final Anonymous Agent {i+1}: {text}" for i, text in enumerate(rounds[-1]))
    final_prompt = (
        "Chair the ReConcile conference. Resolve the final positions by evidence, not majority or source identity. "
        "Choose exactly one allowed locked answer. Return JSON only with keys final_answer, confidence, reason, dissent.\n"
        + final_context
    )
    payload, answer, final_attempts = _finalize(
        client, record, final_prompt, image_loader,
        required_keys=["final_answer", "confidence", "reason", "dissent"],
    )
    return {"prediction": answer, "logical_calls": 9 + final_attempts, "base_logical_calls": 10, "transcript": {"rounds": rounds, "consensus": payload}}
