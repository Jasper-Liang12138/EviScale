from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from pcb_aha.budgeting import estimate_text_tokens
from pcb_aha.contracts import InferenceInput


SYSTEM_ALL_EVIDENCE_ONE_SHOT = (
    "Answer the current multiple-choice problem using the current image and the admitted "
    "external context. Treat the current image as the final authority. A historical label "
    "is not the current answer: transfer it only when the current visual pattern satisfies "
    "the same conditions. A Skill is a procedure rather than a current fact: apply it only "
    "when its required fields are visible and no failure boundary is triggered. Do not vote "
    "by the number of memories or Skills. Return exactly one JSON object containing only "
    "the selected option ID."
)


@dataclass(frozen=True)
class OneShotRequest:
    system: str
    prompt: str
    payload: Mapping[str, Any]
    image_paths: tuple[str, ...]
    allowed_answer_ids: tuple[str, ...]
    diagnostics: Mapping[str, Any]


def select_first_round_admission(trace_row: Mapping[str, Any]) -> Mapping[str, Any]:
    adjudication = trace_row.get("adjudication")
    if isinstance(adjudication, Mapping):
        rounds = adjudication.get("audit_rounds")
        if isinstance(rounds, Sequence) and not isinstance(rounds, (str, bytes)):
            for row in rounds:
                if not isinstance(row, Mapping):
                    continue
                if int(row.get("round_index") or 0) != 1:
                    continue
                admission = row.get("admission")
                if isinstance(admission, Mapping):
                    return admission
    admission = trace_row.get("admission")
    if isinstance(admission, Mapping):
        return admission
    raise ValueError("trace row has no first-round EA admission")


def _raw_memory(
    admission: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    output: list[dict[str, Any]] = []
    assets: list[dict[str, Any]] = []
    image_paths: list[str] = []
    rows = admission.get("raw_experiences")
    if not isinstance(rows, list):
        return output, assets, image_paths
    for admitted in rows[:1]:
        if not isinstance(admitted, Mapping):
            continue
        experience = admitted.get("experience")
        if not isinstance(experience, Mapping):
            continue
        problem = experience.get("problem")
        answer = experience.get("answer")
        metadata = admitted.get("metadata")
        prompt_payload = (
            metadata.get("prompt_payload")
            if isinstance(metadata, Mapping)
            and isinstance(metadata.get("prompt_payload"), Mapping)
            else {}
        )
        problem = problem if isinstance(problem, Mapping) else {}
        answer = answer if isinstance(answer, Mapping) else {}
        sample_id = str(problem.get("sample_id") or experience.get("experience_id") or "")
        output.append({
            "experience_id": str(experience.get("experience_id") or sample_id),
            "historical_question": str(
                prompt_payload.get("historical_question")
                or problem.get("question")
                or ""
            ),
            "historical_label_text": str(answer.get("content") or ""),
            "visual_signature": dict(prompt_payload.get("visual_signature") or {}),
            "raw_transfer_used": bool(prompt_payload.get("raw_transfer_used", True)),
            "blocked_fields": list(prompt_payload.get("blocked_fields") or []),
            "partial_fields": list(prompt_payload.get("partial_fields") or []),
        })
        media_assets = problem.get("media_assets")
        if not isinstance(media_assets, list):
            continue
        for asset in media_assets:
            if not isinstance(asset, Mapping) or asset.get("modality") != "image":
                continue
            uri = str(asset.get("uri") or "")
            if not uri:
                continue
            assets.append({
                "asset_id": (
                    f"historical:{sample_id}:{str(asset.get('asset_id') or 'image')}"
                ),
                "role": "HISTORICAL",
                "modality": "image",
            })
            image_paths.append(uri)
    return output, assets, image_paths


def _skills(admission: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = admission.get("admitted_skills")
    if not isinstance(rows, list):
        return []
    allowed_fields = (
        "skill_id",
        "question_intent",
        "visual_dimensions",
        "required_visual_fields",
        "applicability_conditions",
        "procedure",
        "failure_boundaries",
        "admission_mode",
    )
    return [
        {key: row[key] for key in allowed_fields if key in row}
        for row in rows[:3]
        if isinstance(row, Mapping)
    ]


def prepare_one_shot_request(
    query: InferenceInput,
    admission: Mapping[str, Any],
    *,
    input_token_limit: int = 12000,
) -> OneShotRequest:
    if not query.options:
        raise ValueError("All-Evidence One-Shot requires multiple-choice options")
    image_sequence: list[dict[str, Any]] = []
    image_paths: list[str] = []
    for asset in query.media_assets:
        if asset.modality.value != "image":
            continue
        image_sequence.append({
            "asset_id": f"current:{asset.asset_id}",
            "role": "CURRENT",
            "modality": "image",
        })
        image_paths.append(asset.uri)
    raw_memory, historical_assets, historical_paths = _raw_memory(admission)
    image_sequence.extend(historical_assets)
    image_paths.extend(historical_paths)
    payload = {
        "query": {
            "sample_id": query.sample_id,
            "question": query.question,
            "options": [
                {"option_id": option.option_id, "content": option.content}
                for option in query.options
            ],
        },
        "image_sequence": image_sequence,
        "raw_memory": raw_memory,
        "skills": _skills(admission),
    }
    serialized = json.dumps(payload, ensure_ascii=False)
    estimated_input_tokens = estimate_text_tokens(serialized)
    prompt = (
        f"{serialized}\n"
        "Use all admitted material as optional context, verify it against the current image, "
        "and return only {\"answer\": \"<option_id>\"}."
    )
    return OneShotRequest(
        system=SYSTEM_ALL_EVIDENCE_ONE_SHOT,
        prompt=prompt,
        payload=payload,
        image_paths=tuple(image_paths),
        allowed_answer_ids=tuple(option.option_id for option in query.options),
        diagnostics={
            "input_token_limit": input_token_limit,
            "estimated_input_tokens": estimated_input_tokens,
            "protected_over_budget": estimated_input_tokens > input_token_limit,
            "raw_memory_count": len(raw_memory),
            "skill_count": len(payload["skills"]),
            "image_count": len(image_paths),
        },
    )


def answer_response_schema(answer_ids: Sequence[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "answer": {"type": "string", "enum": list(answer_ids)},
        },
        "required": ["answer"],
        "additionalProperties": False,
    }


def validate_source_trace_contract(
    *,
    rows: Sequence[Mapping[str, Any]],
    expected_sample_ids: Sequence[str],
    actual_trace_sha256: str,
    contract: Mapping[str, Any],
    requested_model: str,
    base_seed: int,
) -> dict[str, Any]:
    if (
        contract.get("campaign_owner") != "keke"
        or contract.get("campaign_id") != "keke-task2-multiseed-v1"
    ):
        raise ValueError("source campaign identity mismatch")
    contract_trace_sha256 = str(contract.get("trace_sha256") or "")
    if actual_trace_sha256 != contract_trace_sha256:
        raise ValueError("source trace hash mismatch")
    contract_model = str(contract.get("model") or "")
    if requested_model != contract_model:
        raise ValueError("source model mismatch")
    try:
        contract_seed = int(contract.get("base_seed"))
    except (TypeError, ValueError) as error:
        raise ValueError("source base seed mismatch") from error
    if int(base_seed) != contract_seed:
        raise ValueError("source base seed mismatch")
    expected_count = int(contract.get("expected_samples") or 0)
    if expected_count not in {2, 100}:
        raise ValueError("source contract expected_samples must be 2 or 100")

    trace_ids: list[str] = []
    successful_ids: set[str] = set()
    skipped_ids: set[str] = set()
    for row in rows:
        sample_id = str(row.get("sample_id") or "")
        if not sample_id:
            raise ValueError("source sample IDs mismatch")
        if sample_id not in trace_ids:
            trace_ids.append(sample_id)
        if row.get("skipped"):
            if sample_id in successful_ids:
                continue
            if sample_id in skipped_ids:
                raise ValueError("source trace contains duplicate sample IDs")
            skipped_ids.add(sample_id)
            continue
        if sample_id in successful_ids:
            raise ValueError("source trace contains duplicate sample IDs")
        successful_ids.add(sample_id)
        skipped_ids.discard(sample_id)

    available_sample_ids = [
        sample_id for sample_id in trace_ids if sample_id in successful_ids
    ]
    skipped_sample_ids = [
        sample_id for sample_id in trace_ids if sample_id in skipped_ids
    ]
    expected_ids = [str(item) for item in expected_sample_ids]
    contract_ids = [str(item) for item in (contract.get("sample_ids") or [])]
    if (
        len(trace_ids) != expected_count
        or len(expected_ids) != expected_count
        or len(contract_ids) != expected_count
        or set(trace_ids) != set(expected_ids)
        or set(contract_ids) != set(expected_ids)
    ):
        raise ValueError("source sample IDs mismatch")

    contract_available_ids = [
        str(item) for item in (contract.get("available_sample_ids") or [])
    ]
    contract_skipped_ids = [
        str(item) for item in (contract.get("skipped_sample_ids") or [])
    ]
    try:
        contract_completed = int(contract.get("completed"))
        contract_skipped = int(contract.get("skipped"))
    except (TypeError, ValueError) as error:
        raise ValueError("source sample partition mismatch") from error
    if (
        len(contract_available_ids) != len(set(contract_available_ids))
        or len(contract_skipped_ids) != len(set(contract_skipped_ids))
        or set(contract_available_ids) & set(contract_skipped_ids)
        or set(contract_available_ids) | set(contract_skipped_ids)
        != set(contract_ids)
        or set(contract_available_ids) != set(available_sample_ids)
        or set(contract_skipped_ids) != set(skipped_sample_ids)
        or contract_completed != len(contract_available_ids)
        or contract_skipped != len(contract_skipped_ids)
        or contract_completed + contract_skipped != expected_count
    ):
        raise ValueError("source sample partition mismatch")
    return {
        "sample_count": expected_count,
        "sample_ids": expected_ids,
        "available_sample_ids": available_sample_ids,
        "skipped_sample_ids": skipped_sample_ids,
        "trace_sha256": actual_trace_sha256,
        "model": requested_model,
        "base_seed": int(base_seed),
        "source_job_id": str(contract.get("source_job_id") or ""),
    }


def run_one_shot(
    client: Any,
    request: OneShotRequest,
    *,
    seed: int = 13,
    max_tokens: int = 100,
    retry_max_tokens: int = 300,
) -> str:
    response = client.generate_json(
        system=request.system,
        prompt=request.prompt,
        image_paths=request.image_paths,
        max_tokens=max_tokens,
        retry_max_tokens=retry_max_tokens,
        required_keys={"answer"},
        repair_prompt=(
            request.prompt
            + "\nRETRY: Return one compact JSON object containing only the answer field."
        ),
        response_schema=answer_response_schema(request.allowed_answer_ids),
        temperature=0.0,
        top_p=1.0,
        seed=seed,
    )
    answer = str(response.payload.get("answer") or "").strip().upper()
    if answer not in request.allowed_answer_ids:
        raise ValueError(f"invalid one-shot answer: {answer}")
    return answer


def summarize_results(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_total: int,
    reference_metrics: Mapping[str, float],
) -> dict[str, Any]:
    completed = [row for row in rows if row.get("answer") and not row.get("skipped")]
    correct = sum(bool(row.get("correct")) for row in completed)
    skipped = sum(bool(row.get("skipped")) for row in rows)
    accuracy = correct / expected_total if expected_total else 0.0
    coverage = len(completed) / expected_total if expected_total else 0.0
    return {
        "total": expected_total,
        "completed": len(completed),
        "correct": correct,
        "accuracy": accuracy,
        "coverage": coverage,
        "skipped": skipped,
        "reference_comparison": {
            name: {
                "accuracy": float(value),
                "delta": accuracy - float(value),
            }
            for name, value in reference_metrics.items()
        },
    }


def paired_reference_comparison(
    rows: Sequence[Mapping[str, Any]],
    reference_rows: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    both_correct = 0
    one_shot_only = 0
    reference_only = 0
    both_wrong = 0
    gains: list[str] = []
    regressions: list[str] = []
    shared = 0
    for row in rows:
        sample_id = str(row.get("sample_id") or "")
        reference = reference_rows.get(sample_id)
        if not sample_id or reference is None or row.get("skipped"):
            continue
        decision = reference.get("decision")
        gold = reference.get("gold_answer")
        if not isinstance(decision, Mapping) or not isinstance(gold, Mapping):
            continue
        reference_correct = (
            str(decision.get("final_answer") or "")
            == str(gold.get("answer_id") or "")
        )
        one_shot_correct = bool(row.get("correct"))
        shared += 1
        if one_shot_correct and reference_correct:
            both_correct += 1
        elif one_shot_correct:
            one_shot_only += 1
            gains.append(sample_id)
        elif reference_correct:
            reference_only += 1
            regressions.append(sample_id)
        else:
            both_wrong += 1
    return {
        "shared": shared,
        "both_correct": both_correct,
        "one_shot_only_correct": one_shot_only,
        "reference_only_correct": reference_only,
        "both_wrong": both_wrong,
        "net_gain": one_shot_only - reference_only,
        "one_shot_gain_sample_ids": gains,
        "one_shot_regression_sample_ids": regressions,
    }
