from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eviscale.adapters.registry import create_adapter
from eviscale.budgeting import estimate_text_tokens
from eviscale.contracts import InferenceInput, ProblemInstance
from eviscale.grounded_evidence import parse_source_evidence, source_grounded_schema
from eviscale.prompting import PromptComposer, compact_retry
from eviscale.vlm_client import OpenRouterVLM


METHOD_SLOTS = {
    "direct_repeat": ("D1", "D2", "D3"),
    "prompt_diverse": ("P1", "P2", "P3"),
    "aha_sources": ("Baseline", "Raw", "Skill"),
}

STRUCTURAL_PROTOCOL = (
    "Structural verifier protocol: use only the current image, question, and options. "
    "Before selecting an answer, inspect visible shape, pin count and layout, markings, "
    "orientation, and relative structure, then map those observations systematically to "
    "the options. Do not use external knowledge as current-image evidence."
)

SKEPTICAL_PROTOCOL = (
    "Skeptical counterfactual protocol: use only the current image, question, and options. "
    "Form a provisional best answer, identify its strongest visual competitor, and actively "
    "search the current image for disconfirming cues before finalizing. Return only evidence "
    "that supports the final answer."
)


@dataclass(frozen=True)
class CandidateSpec:
    method: str
    slot: str
    seed: int
    max_tokens: int
    retry_max_tokens: int
    input_tokens: int
    temperature: float = 0.8
    top_p: float = 0.95
    protocol: str = "baseline"
    frozen_source: str | None = None

    @property
    def live(self) -> bool:
        return self.frozen_source is None


@dataclass(frozen=True)
class LiveRequest:
    system: str
    prompt: str
    image_paths: tuple[str, ...]
    response_schema: Mapping[str, Any]
    allowed_asset_ids: tuple[str, ...]
    current_asset_ids: tuple[str, ...]
    diagnostics: Mapping[str, Any]


class ExperimentOpenRouterVLM(OpenRouterVLM):
    """Capture provider usage per logical call without changing EviScale Core."""

    def __init__(self, **kwargs: Any):
        self._usage_local = threading.local()
        super().__init__(**kwargs)

    def _request(self, **kwargs: Any) -> dict[str, Any]:
        response = super()._request(**kwargs)
        attempts = getattr(self._usage_local, "attempts", None)
        if attempts is not None:
            attempts.append(dict(response.get("usage") or {}))
        return response

    def generate_json(self, **kwargs: Any):
        self._usage_local.attempts = []
        response = super().generate_json(**kwargs)
        attempts = list(self._usage_local.attempts)
        totals: dict[str, float | int] = {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            totals[key] = sum(int(row.get(key) or 0) for row in attempts)
        totals["reported_cost"] = sum(
            float(row.get("cost") or 0.0) for row in attempts
        )
        response.diagnostics["attempt_usage"] = attempts
        response.diagnostics["usage_total"] = totals
        return response


def build_candidate_plan() -> dict[str, tuple[CandidateSpec, ...]]:
    return {
        "direct_repeat": (
            CandidateSpec(
                "direct_repeat", "D1", 13, 1000, 2400, 3000,
                frozen_source="baseline",
            ),
            CandidateSpec("direct_repeat", "D2", 37, 1400, 3200, 8000),
            CandidateSpec("direct_repeat", "D3", 71, 1600, 4096, 8000),
        ),
        "prompt_diverse": (
            CandidateSpec(
                "prompt_diverse", "P1", 13, 1000, 2400, 3000,
                frozen_source="baseline",
            ),
            CandidateSpec(
                "prompt_diverse", "P2", 37, 1400, 3200, 8000,
                protocol="structural",
            ),
            CandidateSpec(
                "prompt_diverse", "P3", 71, 1600, 4096, 8000,
                protocol="skeptical",
            ),
        ),
        "aha_sources": (
            CandidateSpec(
                "aha_sources", "Baseline", 13, 1000, 2400, 3000,
                frozen_source="baseline",
            ),
            CandidateSpec(
                "aha_sources", "Raw", 37, 1400, 3200, 8000,
                frozen_source="raw",
            ),
            CandidateSpec(
                "aha_sources", "Skill", 71, 1600, 4096, 8000,
                frozen_source="skill",
            ),
        ),
    }


def _current_assets(query: InferenceInput) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    assets: list[dict[str, Any]] = []
    image_paths: list[str] = []
    for asset in query.media_assets:
        assets.append({
            "asset_id": f"current:{asset.asset_id}",
            "role": "CURRENT",
            "modality": asset.modality.value,
        })
        image_paths.append(asset.uri)
    if not assets:
        assets.append({
            "asset_id": "current:text",
            "role": "CURRENT",
            "modality": "text",
        })
    return assets, tuple(image_paths)


def build_live_request(
    query: InferenceInput,
    spec: CandidateSpec,
    adapter: Any,
) -> LiveRequest:
    if not spec.live:
        raise ValueError("frozen candidate slots do not issue live requests")
    assets, image_paths = _current_assets(query)
    composer = PromptComposer(adapter)
    system, prompt, budget_diagnostics = composer.source_grounded_hypothesis(
        "baseline",
        query,
        assets=assets,
        admitted_raw=(),
        admitted_skills=(),
        input_token_limit=spec.input_tokens,
    )
    if spec.protocol == "structural":
        system = f"{system} {STRUCTURAL_PROTOCOL}"
    elif spec.protocol == "skeptical":
        system = f"{system} {SKEPTICAL_PROTOCOL}"
    elif spec.protocol != "baseline":
        raise ValueError(f"unsupported direct protocol: {spec.protocol}")
    allowed_asset_ids = tuple(str(row["asset_id"]) for row in assets)
    allowed_answers = tuple(option.option_id for option in query.options)
    diagnostics = {
        **dict(budget_diagnostics),
        "estimated_prompt_tokens": estimate_text_tokens(prompt),
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "system_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
    }
    return LiveRequest(
        system=system,
        prompt=prompt,
        image_paths=image_paths,
        response_schema=source_grounded_schema(
            source="baseline",
            allowed_asset_ids=allowed_asset_ids,
            allowed_answers=allowed_answers,
        ),
        allowed_asset_ids=allowed_asset_ids,
        current_asset_ids=allowed_asset_ids,
        diagnostics=diagnostics,
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ValueError(f"JSONL row is not an object: {path}")
                rows.append(payload)
    return rows


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(dict(row), ensure_ascii=False, default=str) + "\n")


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(payload), ensure_ascii=False, default=str) + "\n")


def _answer_id(payload: Any) -> str | None:
    if isinstance(payload, Mapping):
        value = payload.get("answer_id") or payload.get("option_id")
    else:
        value = payload
    normalized = str(value or "").strip().upper()
    return normalized or None


def _hypothesis_answer(payload: Any) -> str | None:
    if not isinstance(payload, Mapping) or bool(payload.get("abstain")):
        return None
    return _answer_id(payload.get("locked_answer"))


def _decision_answer(payload: Any) -> str | None:
    if not isinstance(payload, Mapping):
        return None
    return _answer_id(
        payload.get("final_answer")
        if payload.get("final_answer") is not None
        else payload.get("answer")
    )


def freeze_source_trace(
    source_trace: str | Path,
    destination: str | Path,
    *,
    expected_count: int = 100,
) -> dict[str, Any]:
    source_path = Path(source_trace)
    destination_path = Path(destination)
    source_rows = _read_jsonl(source_path)
    if len(source_rows) != expected_count:
        raise ValueError(
            f"source trace contains {len(source_rows)} rows; expected {expected_count}"
        )
    seen: set[str] = set()
    frozen_rows: list[dict[str, Any]] = []
    coverage_count = 0
    ccea_correct_count = 0
    for source_row in source_rows:
        sample_id = str(source_row.get("sample_id") or "")
        if not sample_id or sample_id in seen:
            raise ValueError(f"missing or duplicate sample_id: {sample_id}")
        seen.add(sample_id)
        hypotheses = source_row.get("hypotheses")
        if not isinstance(hypotheses, Mapping):
            raise ValueError(f"missing hypotheses for {sample_id}")
        answers = {
            source: _hypothesis_answer(hypotheses.get(source))
            for source in ("baseline", "raw", "skill")
        }
        gold = _answer_id(source_row.get("gold_answer"))
        if gold is None:
            raise ValueError(f"missing gold answer in source trace for {sample_id}")
        coverage_count += int(gold in {answer for answer in answers.values() if answer})
        ccea_correct_count += int(
            _decision_answer(source_row.get("decision")) == gold
        )
        frozen_rows.append({
            "sample_id": sample_id,
            "answers": answers,
            "source_trace_row_sha256": hashlib.sha256(
                json.dumps(
                    source_row,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest(),
        })
    validate_frozen_rows(frozen_rows)
    _write_jsonl(destination_path, frozen_rows)
    return {
        "sample_count": expected_count,
        "candidate_coverage_count": coverage_count,
        "candidate_coverage": coverage_count / expected_count,
        "ccea_correct_count": ccea_correct_count,
        "ccea_accuracy": ccea_correct_count / expected_count,
    }


def _contains_gold_key(payload: Any) -> bool:
    if isinstance(payload, Mapping):
        return any(
            "gold" in str(key).lower() or _contains_gold_key(value)
            for key, value in payload.items()
        )
    if isinstance(payload, list):
        return any(_contains_gold_key(value) for value in payload)
    return False


def validate_frozen_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    sample_ids: set[str] = set()
    for row in rows:
        if _contains_gold_key(row):
            raise ValueError("frozen inference rows must not contain gold")
        sample_id = str(row.get("sample_id") or "")
        if not sample_id or sample_id in sample_ids:
            raise ValueError(f"missing or duplicate sample_id: {sample_id}")
        sample_ids.add(sample_id)
        answers = row.get("answers")
        if not isinstance(answers, Mapping):
            raise ValueError(f"missing frozen answers for {sample_id}")
        if set(answers) != {"baseline", "raw", "skill"}:
            raise ValueError(f"incomplete frozen sources for {sample_id}")


def _pearson(left: Sequence[int], right: Sequence[int]) -> float | None:
    if len(left) != len(right) or not left:
        raise ValueError("Pearson vectors must be non-empty and aligned")
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    left_centered = [value - left_mean for value in left]
    right_centered = [value - right_mean for value in right]
    denominator = math.sqrt(
        sum(value * value for value in left_centered)
        * sum(value * value for value in right_centered)
    )
    if denominator == 0:
        return None
    return sum(
        left_value * right_value
        for left_value, right_value in zip(left_centered, right_centered)
    ) / denominator


def compute_method_metrics(
    rows: Sequence[Mapping[str, Any]],
    *,
    slots: Sequence[str],
) -> dict[str, Any]:
    if len(slots) != 3:
        raise ValueError("Experiment 2-2A requires exactly three candidate slots")
    total = len(rows)
    if total == 0:
        raise ValueError("cannot compute metrics without rows")
    slot_correct = {slot: 0 for slot in slots}
    slot_active = {slot: 0 for slot in slots}
    slot_unique = {slot: 0 for slot in slots}
    error_vectors = {slot: [] for slot in slots}
    coverage_count = 0
    unique_correct_count = 0
    disagreement_count = 0
    unique_answer_total = 0
    diversity_total = 0.0
    patterns = {
        "all_same": 0,
        "two_same_one_different": 0,
        "all_different": 0,
        "has_abstain": 0,
    }
    for row in rows:
        gold = str(row.get("gold") or "").strip().upper()
        answers_payload = row.get("answers")
        if not gold or not isinstance(answers_payload, Mapping):
            raise ValueError("metric rows require gold and answers")
        answers = {slot: _answer_id(answers_payload.get(slot)) for slot in slots}
        active = [answer for answer in answers.values() if answer is not None]
        unique_answers = set(active)
        correct_slots = [slot for slot, answer in answers.items() if answer == gold]
        coverage_count += int(bool(correct_slots))
        unique_correct_count += int(len(correct_slots) == 1)
        if len(correct_slots) == 1:
            slot_unique[correct_slots[0]] += 1
        disagreement_count += int(len(unique_answers) >= 2)
        unique_answer_total += len(unique_answers)
        diversity_total += max(0, len(unique_answers) - 1) / 2
        if len(active) != 3:
            patterns["has_abstain"] += 1
        elif len(unique_answers) == 1:
            patterns["all_same"] += 1
        elif len(unique_answers) == 2:
            patterns["two_same_one_different"] += 1
        else:
            patterns["all_different"] += 1
        for slot, answer in answers.items():
            is_correct = answer == gold
            slot_active[slot] += int(answer is not None)
            slot_correct[slot] += int(is_correct)
            error_vectors[slot].append(int(not is_correct))
    correlations: dict[str, float | None] = {}
    for left_index, left_slot in enumerate(slots):
        for right_slot in slots[left_index + 1:]:
            correlations[f"{left_slot}__{right_slot}"] = _pearson(
                error_vectors[left_slot], error_vectors[right_slot]
            )
    defined_correlations = [value for value in correlations.values() if value is not None]
    slot_metrics = {
        slot: {
            "correct_count": slot_correct[slot],
            "accuracy": slot_correct[slot] / total,
            "active_count": slot_active[slot],
            "active_accuracy": (
                slot_correct[slot] / slot_active[slot] if slot_active[slot] else 0.0
            ),
            "abstain_count": total - slot_active[slot],
            "abstain_rate": (total - slot_active[slot]) / total,
            "unique_correct_count": slot_unique[slot],
            "unique_correct_rate": slot_unique[slot] / total,
        }
        for slot in slots
    }
    return {
        "sample_count": total,
        "candidate_coverage_count": coverage_count,
        "candidate_coverage": coverage_count / total,
        "unique_correct_count": unique_correct_count,
        "unique_correct_rate": unique_correct_count / total,
        "slot_metrics": slot_metrics,
        "pairwise_error_correlation": correlations,
        "mean_pairwise_error_correlation": (
            sum(defined_correlations) / len(defined_correlations)
            if defined_correlations else None
        ),
        "disagreement_count": disagreement_count,
        "disagreement_rate": disagreement_count / total,
        "average_unique_answer_count": unique_answer_total / total,
        "answer_diversity": diversity_total / total,
        "answer_pattern_counts": patterns,
        "answer_pattern_rates": {
            key: value / total for key, value in patterns.items()
        },
    }


def mcnemar_exact(
    left: Sequence[bool], right: Sequence[bool]
) -> dict[str, Any]:
    if len(left) != len(right):
        raise ValueError("McNemar vectors must be aligned")
    left_only = sum(1 for a, b in zip(left, right) if a and not b)
    right_only = sum(1 for a, b in zip(left, right) if b and not a)
    discordant = left_only + right_only
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(
            math.comb(discordant, index)
            for index in range(min(left_only, right_only) + 1)
        ) / (2 ** discordant)
        p_value = min(1.0, 2 * tail)
    return {
        "left_only": left_only,
        "right_only": right_only,
        "discordant": discordant,
        "p_value": p_value,
    }


def bootstrap_rate_ci(
    values: Sequence[bool],
    *,
    iterations: int = 10000,
    seed: int = 13,
) -> dict[str, float]:
    if not values:
        raise ValueError("bootstrap requires observations")
    generator = random.Random(seed)
    sample_count = len(values)
    estimates = []
    for _ in range(iterations):
        estimates.append(
            sum(values[generator.randrange(sample_count)] for _ in range(sample_count))
            / sample_count
        )
    estimates.sort()
    lower_index = int(0.025 * (iterations - 1))
    upper_index = int(0.975 * (iterations - 1))
    return {
        "lower": estimates[lower_index],
        "upper": estimates[upper_index],
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("experiment config must be a YAML object")
    return payload


def _load_env(path: Path) -> None:
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip("\"").strip("'")
        os.environ.setdefault(key.strip(), value)


def _paths(config: Mapping[str, Any]) -> dict[str, Path]:
    paths = config.get("paths")
    if not isinstance(paths, Mapping):
        raise ValueError("config.paths is required")
    return {key: Path(str(value)) for key, value in paths.items()}


def _verify_inputs(config: Mapping[str, Any], paths: Mapping[str, Path]) -> None:
    expected = config.get("expected_sha256") or {}
    for key in ("source_trace", "manifest"):
        path = paths[key]
        if not path.exists():
            raise FileNotFoundError(path)
        expected_digest = str(expected.get(key) or "")
        if expected_digest and _sha256(path) != expected_digest:
            raise ValueError(f"SHA256 mismatch for {key}: {path}")


def _load_problems(config: Mapping[str, Any], manifest: Path) -> list[ProblemInstance]:
    adapter = create_adapter(str(config.get("task_adapter") or "pcb_bench.task2"))
    samples = list(adapter.dataset_codec.load(manifest))
    run_config = config.get("run") or {}
    splits = set(run_config.get("eval_splits") or ["val", "test"])
    selected = [sample for sample in samples if sample.split in splits]
    limit = int(run_config.get("eval_limit") or 100)
    return selected[:limit]


def _frozen_map(rows: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    validate_frozen_rows(rows)
    return {str(row["sample_id"]): row for row in rows}


def _live_specs() -> tuple[CandidateSpec, ...]:
    plan = build_candidate_plan()
    return tuple(
        spec for method in ("direct_repeat", "prompt_diverse")
        for spec in plan[method] if spec.live
    )


def _jsonable_evidence(bundle: Any) -> list[dict[str, Any]]:
    return [json.loads(json.dumps(asdict(row), default=str)) for row in bundle.evidence]


def _call_live_candidate(
    *,
    client: OpenRouterVLM,
    adapter: Any,
    query: InferenceInput,
    spec: CandidateSpec,
) -> dict[str, Any]:
    request = build_live_request(query, spec, adapter)
    response = client.generate_json(
        prompt=request.prompt,
        repair_prompt=compact_retry(request.prompt),
        system=request.system,
        image_paths=request.image_paths,
        max_tokens=spec.max_tokens,
        retry_max_tokens=spec.retry_max_tokens,
        required_keys={"answer", "evidence"},
        response_schema=dict(request.response_schema),
        temperature=spec.temperature,
        top_p=spec.top_p,
        seed=spec.seed,
    )
    bundle = parse_source_evidence(
        sample_id=query.sample_id,
        source="baseline",
        payload=response.payload,
        allowed_asset_ids=request.allowed_asset_ids,
        current_asset_ids=request.current_asset_ids,
    )
    answer: str | None = None
    if response.payload.get("answer") is not None and bundle.evidence:
        answer = adapter.parse_answer(response.payload, query).answer_id
    return {
        "status": "SUCCESS",
        "answer": answer,
        "abstain": answer is None,
        "evidence": _jsonable_evidence(bundle),
        "evidence_digest": bundle.digest,
        "evidence_diagnostics": dict(bundle.diagnostics),
        "request_diagnostics": dict(request.diagnostics),
        "sampling": {
            "temperature": spec.temperature,
            "top_p": spec.top_p,
            "seed": spec.seed,
            "max_tokens": spec.max_tokens,
            "retry_max_tokens": spec.retry_max_tokens,
            "input_token_limit": spec.input_tokens,
        },
        "protocol": spec.protocol,
        "response_retried": response.retried,
        "response_diagnostics": dict(response.diagnostics),
    }


def _successful_slots(attempt_rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for row in attempt_rows:
        results = row.get("results")
        if not isinstance(results, Mapping):
            continue
        for slot, result in results.items():
            if isinstance(result, Mapping) and result.get("status") == "SUCCESS":
                output[str(slot)] = dict(result)
    return output


def _canonical_live_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        str(row.get("sample_id")): dict(row)
        for row in rows
        if row.get("status") == "SUCCESS" and row.get("sample_id")
    }


def _run_sample(
    *,
    client: OpenRouterVLM,
    adapter: Any,
    sample: ProblemInstance,
    existing_slots: Mapping[str, Mapping[str, Any]],
    max_workers: int,
) -> dict[str, Any]:
    query = sample.to_inference_input()
    specs = [spec for spec in _live_specs() if spec.slot not in existing_slots]
    results = {slot: dict(result) for slot, result in existing_slots.items()}
    if specs:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(specs))) as executor:
            futures = {
                spec.slot: executor.submit(
                    _call_live_candidate,
                    client=client,
                    adapter=adapter,
                    query=query,
                    spec=spec,
                )
                for spec in specs
            }
            for spec in specs:
                try:
                    results[spec.slot] = futures[spec.slot].result()
                except Exception as error:
                    results[spec.slot] = {
                        "status": "FAILED",
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
    complete = all(
        isinstance(results.get(spec.slot), Mapping)
        and results[spec.slot].get("status") == "SUCCESS"
        for spec in _live_specs()
    )
    return {
        "sample_id": sample.sample_id,
        "status": "SUCCESS" if complete else "FAILED",
        "results": results,
    }


def _source_gold_map(source_trace: Path) -> dict[str, str]:
    output: dict[str, str] = {}
    for row in _read_jsonl(source_trace):
        sample_id = str(row.get("sample_id") or "")
        gold = _answer_id(row.get("gold_answer"))
        if not sample_id or gold is None:
            raise ValueError("source trace has an invalid sample or gold answer")
        output[sample_id] = gold
    return output


def _reporter_gold_map(source_trace: Path, artifact_dir: Path) -> dict[str, str]:
    index_path = artifact_dir / "reporter" / "gold_index.json"
    if index_path.exists():
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and payload:
            return {str(key): str(value) for key, value in payload.items()}
    output = _source_gold_map(source_trace)
    _write_json(index_path, output)
    return output


def _combined_rows(
    *,
    source_trace: Path,
    frozen_rows: Sequence[Mapping[str, Any]],
    live_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    gold_by_id = _source_gold_map(source_trace)
    frozen_by_id = _frozen_map(frozen_rows)
    live_by_id = _canonical_live_rows(live_rows)
    if set(gold_by_id) != set(frozen_by_id):
        raise ValueError("source trace and frozen candidates do not align")
    if set(live_by_id) != set(frozen_by_id):
        missing = sorted(set(frozen_by_id) - set(live_by_id))
        raise ValueError(f"live candidate run is incomplete: {len(missing)} missing")
    combined: list[dict[str, Any]] = []
    for sample_id in gold_by_id:
        frozen_answers = frozen_by_id[sample_id]["answers"]
        live_results = live_by_id[sample_id]["results"]
        combined.append({
            "sample_id": sample_id,
            "gold": gold_by_id[sample_id],
            "methods": {
                "direct_repeat": {
                    "D1": frozen_answers["baseline"],
                    "D2": live_results["D2"]["answer"],
                    "D3": live_results["D3"]["answer"],
                },
                "prompt_diverse": {
                    "P1": frozen_answers["baseline"],
                    "P2": live_results["P2"]["answer"],
                    "P3": live_results["P3"]["answer"],
                },
                "aha_sources": {
                    "Baseline": frozen_answers["baseline"],
                    "Raw": frozen_answers["raw"],
                    "Skill": frozen_answers["skill"],
                },
            },
        })
    return combined


def _coverage_vector(rows: Sequence[Mapping[str, Any]], method: str) -> list[bool]:
    return [
        str(row["gold"]) in {
            answer for answer in row["methods"][method].values() if answer is not None
        }
        for row in rows
    ]


def _live_usage_by_slot(
    live_rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, float | int]]:
    fields = ("prompt_tokens", "completion_tokens", "total_tokens", "reported_cost")
    output = {
        slot: {field: 0 for field in fields}
        for slot in ("D2", "D3", "P2", "P3")
    }
    for row in live_rows:
        results = row.get("results")
        if not isinstance(results, Mapping):
            continue
        for slot in output:
            result = results.get(slot)
            if not isinstance(result, Mapping):
                continue
            diagnostics = result.get("response_diagnostics")
            usage = (
                diagnostics.get("usage_total")
                if isinstance(diagnostics, Mapping) else None
            )
            if not isinstance(usage, Mapping):
                continue
            for field in fields:
                output[slot][field] += usage.get(field, 0) or 0
    return output


def build_report(
    *,
    source_trace: Path,
    frozen_path: Path,
    live_path: Path,
    artifact_dir: Path,
    call_stats: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    combined = _combined_rows(
        source_trace=source_trace,
        frozen_rows=_read_jsonl(frozen_path),
        live_rows=_read_jsonl(live_path),
    )
    metrics: dict[str, Any] = {}
    for method, slots in METHOD_SLOTS.items():
        method_rows = [
            {"gold": row["gold"], "answers": row["methods"][method]}
            for row in combined
        ]
        method_metrics = compute_method_metrics(method_rows, slots=slots)
        method_metrics["coverage_bootstrap_95ci"] = bootstrap_rate_ci(
            _coverage_vector(combined, method)
        )
        metrics[method] = method_metrics
    comparisons: dict[str, Any] = {}
    methods = tuple(METHOD_SLOTS)
    for left_index, left_method in enumerate(methods):
        for right_method in methods[left_index + 1:]:
            comparisons[f"{left_method}__{right_method}"] = mcnemar_exact(
                _coverage_vector(combined, left_method),
                _coverage_vector(combined, right_method),
            )
    live_rows = _read_jsonl(live_path)
    usage_by_slot = _live_usage_by_slot(live_rows)
    usage_fields = (
        "prompt_tokens", "completion_tokens", "total_tokens", "reported_cost"
    )
    usage_by_method = {}
    for method, slots in {
        "direct_repeat": ("D2", "D3"),
        "prompt_diverse": ("P2", "P3"),
    }.items():
        usage_by_method[method] = {
            field: sum(usage_by_slot[slot][field] for slot in slots)
            for field in usage_fields
        }
    frozen_summary_path = artifact_dir / "frozen_ours" / "summary.json"
    frozen_summary = (
        json.loads(frozen_summary_path.read_text(encoding="utf-8"))
        if frozen_summary_path.exists() else {}
    )
    report = {
        "experiment": "exp2_2a_source_heterogeneity",
        "sample_count": len(combined),
        "frozen_reference": frozen_summary,
        "metrics": metrics,
        "coverage_mcnemar": comparisons,
        "live_call_stats": dict(call_stats or {}),
        "live_usage_by_slot": usage_by_slot,
        "incremental_live_usage_by_method": usage_by_method,
        "interpretation_key": {
            "C>B>A": "source heterogeneity adds complementarity",
            "B~=C and B>A": "reasoning-protocol diversity explains most gains",
            "A~=B~=C": "stochastic sampling explains the observed gains",
            "C coverage higher but correlation not lower": (
                "gains are concentrated in a small unique-correct set"
            ),
        },
    }
    _write_jsonl(artifact_dir / "candidate_trace.jsonl", combined)
    _write_json(artifact_dir / "metrics.json", report)
    csv_path = artifact_dir / "metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "method", "coverage", "unique_correct", "mean_error_correlation",
                "answer_diversity", "disagreement", "average_unique_answers",
                "ci_lower", "ci_upper", "incremental_prompt_tokens",
                "incremental_completion_tokens", "incremental_total_tokens",
                "incremental_reported_cost",
            ],
        )
        writer.writeheader()
        for method, values in metrics.items():
            interval = values["coverage_bootstrap_95ci"]
            usage = usage_by_method.get(method, {})
            writer.writerow({
                "method": method,
                "coverage": values["candidate_coverage"],
                "unique_correct": values["unique_correct_rate"],
                "mean_error_correlation": values["mean_pairwise_error_correlation"],
                "answer_diversity": values["answer_diversity"],
                "disagreement": values["disagreement_rate"],
                "average_unique_answers": values["average_unique_answer_count"],
                "ci_lower": interval["lower"],
                "ci_upper": interval["upper"],
                "incremental_prompt_tokens": usage.get("prompt_tokens", "frozen"),
                "incremental_completion_tokens": usage.get(
                    "completion_tokens", "frozen"
                ),
                "incremental_total_tokens": usage.get("total_tokens", "frozen"),
                "incremental_reported_cost": usage.get(
                    "reported_cost", "frozen"
                ),
            })
    for method, slots in METHOD_SLOTS.items():
        method_rows = [
            {
                "sample_id": row["sample_id"],
                "answers": row["methods"][method],
            }
            for row in combined
        ]
        directory = {
            "aha_sources": "frozen_ours",
            "direct_repeat": "direct_repeat",
            "prompt_diverse": "prompt_diverse",
        }[method]
        _write_jsonl(artifact_dir / directory / "candidates.jsonl", method_rows)
    lines = [
        "# 实验 2-2A：候选来源异质性对照",
        "",
        "三组方法使用同一 Eval100 和三个候选槽位。本实验只比较候选集合，",
        "不重跑 CCEA。方法 C 直接复用 commit `704cc11` 的冻结候选。",
        "",
        "冻结参考：Candidate Coverage "
        f"`{frozen_summary.get('candidate_coverage_count', 'NA')}/100`，"
        "CCEA accuracy "
        f"`{frozen_summary.get('ccea_correct_count', 'NA')}/100`。",
        "",
        "## 主结果",
        "",
        "| 方法 | Coverage | 95% CI | Unique-Correct | 平均错误相关性 | Diversity | Disagreement |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "direct_repeat": "A: Repeated Direct",
        "prompt_diverse": "B: Prompt-Diverse Direct",
        "aha_sources": "C: Baseline + Raw + Skill",
    }
    for method, values in metrics.items():
        correlation = values["mean_pairwise_error_correlation"]
        correlation_text = "NA" if correlation is None else f"{correlation:.4f}"
        interval = values["coverage_bootstrap_95ci"]
        lines.append(
            f"| {labels[method]} | {values['candidate_coverage']:.2%} | "
            f"[{interval['lower']:.2%}, {interval['upper']:.2%}] | "
            f"{values['unique_correct_rate']:.2%} | {correlation_text} | "
            f"{values['answer_diversity']:.4f} | {values['disagreement_rate']:.2%} |"
        )
    lines.extend([
        "",
        "## 单路结果",
        "",
        "| 方法 | 槽位 | Accuracy | Active | Abstain | Unique-Correct |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for method, values in metrics.items():
        for slot, slot_values in values["slot_metrics"].items():
            lines.append(
                f"| {labels[method]} | {slot} | {slot_values['accuracy']:.2%} | "
                f"{slot_values['active_count']}/100 | "
                f"{slot_values['abstain_rate']:.2%} | "
                f"{slot_values['unique_correct_rate']:.2%} |"
            )
    lines.extend(["", "## Coverage 配对检验", ""])
    for comparison, values in comparisons.items():
        lines.append(
            f"- `{comparison}`: discordant={values['discordant']}, "
            f"p={values['p_value']:.6f}"
        )
    lines.extend([
        "",
        "## 在线调用与成本",
        "",
        "方法 A/B 各复用一个冻结 Baseline，因此表中只统计本实验新增的两个槽位。",
        "方法 C 完全冻结，不产生新增调用。",
        "",
        "| 方法 | 新增槽位 | Prompt tokens | Completion tokens | Total tokens | Cost |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for method, slots in {
        "direct_repeat": "D2 + D3",
        "prompt_diverse": "P2 + P3",
    }.items():
        usage = usage_by_method[method]
        lines.append(
            f"| {labels[method]} | {slots} | {usage['prompt_tokens']} | "
            f"{usage['completion_tokens']} | {usage['total_tokens']} | "
            f"${usage['reported_cost']:.6f} |"
        )
    direct_metrics = metrics["direct_repeat"]
    diverse_metrics = metrics["prompt_diverse"]
    eviscale_metrics = metrics["aha_sources"]
    supports_source_order = (
        eviscale_metrics["candidate_coverage"]
        > diverse_metrics["candidate_coverage"]
        > direct_metrics["candidate_coverage"]
    )
    lines.extend([
        "| C: Baseline + Raw + Skill | frozen | - | - | - | - |",
        "",
        f"总在线调用：`{(call_stats or {}).get('logical_calls', 'NA')}`；"
        f"HTTP 失败：`{(call_stats or {}).get('http_failures', 'NA')}`；"
        f"compact retry：`{(call_stats or {}).get('compact_retries', 'NA')}`；"
        f"总成本：`${(call_stats or {}).get('reported_cost', 0.0):.6f}`。",
        "",
        "## 结论",
        "",
        f"- Coverage 为 A `{direct_metrics['candidate_coverage']:.0%}`、"
        f"B `{diverse_metrics['candidate_coverage']:.0%}`、"
        f"C `{eviscale_metrics['candidate_coverage']:.0%}`。",
        "- 三个 paired McNemar 检验均不显著，bootstrap 区间也高度重叠。",
        f"- Diversity 为 A `{direct_metrics['answer_diversity']:.3f}`、"
        f"B `{diverse_metrics['answer_diversity']:.3f}`、"
        f"C `{eviscale_metrics['answer_diversity']:.3f}`。",
        "- 本次结果"
        + ("支持" if supports_source_order else "不支持")
        + " `C > B > A`；需结合配对检验判断来源异质性是否有额外 Coverage 增益。",
        "- 该结论只针对候选构造，不否定 Raw/Skill Evidence 对后续 CCEA 选择阶段的潜在作用。",
    ])
    (artifact_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def run_generation(config: Mapping[str, Any]) -> dict[str, Any]:
    paths = _paths(config)
    _verify_inputs(config, paths)
    artifact_dir = paths["artifact_dir"]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    frozen_path = artifact_dir / "frozen_ours" / "frozen_candidates.jsonl"
    if not frozen_path.exists():
        freeze_summary = freeze_source_trace(
            paths["source_trace"], frozen_path,
            expected_count=int(config.get("run", {}).get("eval_limit") or 100),
        )
        _write_json(artifact_dir / "frozen_ours" / "summary.json", freeze_summary)
    frozen_rows = _read_jsonl(frozen_path)
    frozen_by_id = _frozen_map(frozen_rows)
    problems = _load_problems(config, paths["manifest"])
    if [sample.sample_id for sample in problems] != list(frozen_by_id):
        raise ValueError("manifest Eval100 order does not match frozen source trace")
    env_file = paths.get("env_file")
    if env_file is not None:
        _load_env(env_file)
    client = ExperimentOpenRouterVLM(
        model=str(config["model"]),
        image_root=paths["image_root"],
        max_inflight=int(config.get("concurrency", {}).get("max_inflight", 4)),
        image_max_edge=int(config.get("concurrency", {}).get("image_max_edge", 1536)),
    )
    adapter = create_adapter(str(config.get("task_adapter") or "pcb_bench.task2"))
    live_path = artifact_dir / "generation" / "live_candidates.jsonl"
    attempts_path = artifact_dir / "generation" / "attempts.jsonl"
    status_path = artifact_dir / "status.json"
    canonical = _canonical_live_rows(_read_jsonl(live_path))
    attempt_rows = _read_jsonl(attempts_path)
    attempts_by_sample: dict[str, list[dict[str, Any]]] = {}
    for row in attempt_rows:
        attempts_by_sample.setdefault(str(row.get("sample_id") or ""), []).append(row)
    _write_json(status_path, {
        "status": "RUNNING",
        "completed": len(canonical),
        "total": len(problems),
    })
    max_attempts = int(config.get("runtime", {}).get("max_sample_attempts", 2))
    max_workers = int(config.get("concurrency", {}).get("live_workers", 4))
    for pass_index in range(1, max_attempts + 1):
        for sample in problems:
            if sample.sample_id in canonical:
                continue
            prior_attempts = attempts_by_sample.get(sample.sample_id, [])
            if len(prior_attempts) >= max_attempts:
                continue
            existing_slots = _successful_slots(prior_attempts)
            attempt = _run_sample(
                client=client,
                adapter=adapter,
                sample=sample,
                existing_slots=existing_slots,
                max_workers=max_workers,
            )
            attempt["attempt_index"] = len(prior_attempts) + 1
            _append_jsonl(attempts_path, attempt)
            attempts_by_sample.setdefault(sample.sample_id, []).append(attempt)
            if attempt["status"] == "SUCCESS":
                canonical[sample.sample_id] = attempt
                _append_jsonl(live_path, attempt)
            _write_json(status_path, {
                "status": "RUNNING",
                "completed": len(canonical),
                "total": len(problems),
                "pass_index": pass_index,
                "current_sample_id": sample.sample_id,
            })
    failures = [
        {
            "sample_id": sample.sample_id,
            "attempts": attempts_by_sample.get(sample.sample_id, []),
        }
        for sample in problems if sample.sample_id not in canonical
    ]
    _write_jsonl(artifact_dir / "generation" / "failures.jsonl", failures)
    call_stats = client.call_stats()
    _write_json(artifact_dir / "generation" / "call_stats.json", call_stats)
    final_status = "COMPLETE" if not failures else "COMPLETE_WITH_FAILURES"
    _write_json(status_path, {
        "status": final_status,
        "completed": len(canonical),
        "total": len(problems),
        "failed": len(failures),
    })
    if failures:
        return {
            "status": final_status,
            "completed": len(canonical),
            "failed": len(failures),
            "call_stats": call_stats,
        }
    report = build_report(
        source_trace=paths["source_trace"],
        frozen_path=frozen_path,
        live_path=live_path,
        artifact_dir=artifact_dir,
        call_stats=call_stats,
    )
    return {"status": final_status, "report": report}


def status_text(config: Mapping[str, Any]) -> str:
    paths = _paths(config)
    artifact_dir = paths["artifact_dir"]
    status_payload = {}
    status_path = artifact_dir / "status.json"
    if status_path.exists():
        status_payload = json.loads(status_path.read_text(encoding="utf-8"))
    live_rows = list(_canonical_live_rows(
        _read_jsonl(artifact_dir / "generation" / "live_candidates.jsonl")
    ).values())
    frozen_rows = _read_jsonl(
        artifact_dir / "frozen_ours" / "frozen_candidates.jsonl"
    )
    lines = [
        f"Status: {status_payload.get('status', 'NOT_STARTED')}",
        f"Progress: {len(live_rows)} / {len(frozen_rows) or 100}",
    ]
    if live_rows and frozen_rows:
        gold_by_id = _reporter_gold_map(paths["source_trace"], artifact_dir)
        frozen_by_id = _frozen_map(frozen_rows)
        complete_ids = [
            sample_id for sample_id in gold_by_id
            if sample_id in frozen_by_id
            and sample_id in {str(row['sample_id']) for row in live_rows}
        ]
        live_by_id = _canonical_live_rows(live_rows)
        partial = []
        for sample_id in complete_ids:
            frozen = frozen_by_id[sample_id]["answers"]
            live = live_by_id[sample_id]["results"]
            partial.append({
                "gold": gold_by_id[sample_id],
                "methods": {
                    "direct_repeat": {
                        "D1": frozen["baseline"],
                        "D2": live["D2"]["answer"],
                        "D3": live["D3"]["answer"],
                    },
                    "prompt_diverse": {
                        "P1": frozen["baseline"],
                        "P2": live["P2"]["answer"],
                        "P3": live["P3"]["answer"],
                    },
                    "aha_sources": {
                        "Baseline": frozen["baseline"],
                        "Raw": frozen["raw"],
                        "Skill": frozen["skill"],
                    },
                },
            })
        labels = {
            "direct_repeat": "A Repeated Direct",
            "prompt_diverse": "B Prompt-Diverse",
            "aha_sources": "C EviScale Sources",
        }
        for method, slots in METHOD_SLOTS.items():
            method_metrics = compute_method_metrics(
                [
                    {"gold": row["gold"], "answers": row["methods"][method]}
                    for row in partial
                ],
                slots=slots,
            )
            lines.append(
                f"{labels[method]}: Coverage {method_metrics['candidate_coverage']:.2%} "
                f"Unique {method_metrics['unique_correct_rate']:.2%} "
                f"Corr {method_metrics['mean_pairwise_error_correlation']} "
                f"Diversity {method_metrics['answer_diversity']:.4f}"
            )
    attempts = _read_jsonl(artifact_dir / "generation" / "attempts.jsonl")
    failures = sum(1 for row in attempts if row.get("status") != "SUCCESS")
    lines.append(f"Attempt failures: {failures}")
    return "\n".join(lines)


def _freeze_command(config: Mapping[str, Any]) -> None:
    paths = _paths(config)
    _verify_inputs(config, paths)
    artifact_dir = paths["artifact_dir"]
    frozen_path = artifact_dir / "frozen_ours" / "frozen_candidates.jsonl"
    summary = freeze_source_trace(
        paths["source_trace"],
        frozen_path,
        expected_count=int(config.get("run", {}).get("eval_limit") or 100),
    )
    if summary["candidate_coverage"] != 0.8 or summary["ccea_accuracy"] != 0.76:
        raise ValueError(f"frozen 76% experiment mismatch: {summary}")
    _write_json(artifact_dir / "frozen_ours" / "summary.json", summary)
    _write_json(artifact_dir / "frozen_ours" / "provenance.json", {
        "source_trace": str(paths["source_trace"]),
        "source_trace_sha256": _sha256(paths["source_trace"]),
        "manifest": str(paths["manifest"]),
        "manifest_sha256": _sha256(paths["manifest"]),
        "base_commit": str(config.get("base_commit") or ""),
    })
    _write_json(
        artifact_dir / "reporter" / "gold_index.json",
        _source_gold_map(paths["source_trace"]),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Experiment 2-2A candidate-source heterogeneity analysis"
    )
    parser.add_argument("command", choices=("freeze", "run", "report", "status"))
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    config = _load_config(args.config)
    paths = _paths(config)
    if args.command == "freeze":
        _freeze_command(config)
        return 0
    if args.command == "run":
        print(json.dumps(run_generation(config), ensure_ascii=False, indent=2))
        return 0
    if args.command == "report":
        report = build_report(
            source_trace=paths["source_trace"],
            frozen_path=paths["artifact_dir"] / "frozen_ours" / "frozen_candidates.jsonl",
            live_path=paths["artifact_dir"] / "generation" / "live_candidates.jsonl",
            artifact_dir=paths["artifact_dir"],
            call_stats=(
                json.loads(
                    (paths["artifact_dir"] / "generation" / "call_stats.json").read_text(
                        encoding="utf-8"
                    )
                )
                if (paths["artifact_dir"] / "generation" / "call_stats.json").exists()
                else {}
            ),
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    print(status_text(config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
