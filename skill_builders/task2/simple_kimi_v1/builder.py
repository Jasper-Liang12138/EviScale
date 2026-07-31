from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from eviscale.adapters.task2 import filter_samples, load_manifest
from eviscale.contracts import ProblemInstance, SkillBankArtifact
from eviscale.adapters.task2.admission import Task2AdmissionPolicy
from eviscale.vlm_client import OpenRouterVLM


BUILDER_ID = "task2.simple_kimi_v1"
BUILDER_VERSION = "simple_kimi_v1"
SYSTEM_INDUCTION = (
    "You induce reusable PCB visual reasoning skills. Skills are procedures, not answer keys. "
    "Use only the supplied samples and return exactly one JSON object."
)
INTENT_OUTPUT_RANGES: Dict[str, tuple[int, int]] = {
    "application_function": (10, 14),
    "component_family": (8, 11),
    "relational_structure": (7, 10),
    "package_recognition": (3, 5),
    "routing": (3, 5),
}
REQUIRED_SKILL_FIELDS = {
    "visual_dimensions",
    "required_visual_fields",
    "applicability_conditions",
    "procedure",
    "failure_boundaries",
    "support_sample_ids",
}
ANSWER_LEAK_PATTERN = re.compile(
    r"\b(?:answer|option|choice)\s*(?:is\s*)?[A-E]\b", re.IGNORECASE,
)
_ADMISSION = Task2AdmissionPolicy()


@dataclass(frozen=True)
class BuildSettings:
    manifest: Path
    image_root: Path
    out: Path
    provisional_out: Path
    trace_out: Path
    coverage_out: Path
    duplicate_report_out: Path
    model: str = "moonshotai/kimi-k2.5"
    train_limit: int = 170
    batch_size: int = 8
    first_level_max_tokens: int = 6000
    second_level_max_tokens: int = 8000
    intent_filter: Optional[str] = None

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "BuildSettings":
        path_fields = {
            "manifest", "image_root", "out", "provisional_out", "trace_out",
            "coverage_out", "duplicate_report_out",
        }
        values = dict(payload)
        for field in path_fields:
            if field not in values:
                raise ValueError(f"missing builder setting: {field}")
            values[field] = Path(values[field])
        return cls(**values)


def normalize_text(value: Any) -> str:
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def token_set(value: Any) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", normalize_text(value)))


def jaccard(left: Any, right: Any) -> float:
    left_tokens = token_set(left)
    right_tokens = token_set(right)
    return (
        len(left_tokens & right_tokens) / len(left_tokens | right_tokens)
        if left_tokens and right_tokens else 0.0
    )


def chunked(rows: Sequence[ProblemInstance], size: int) -> List[List[ProblemInstance]]:
    if size <= 0:
        raise ValueError("batch_size must be positive")
    return [list(rows[start:start + size]) for start in range(0, len(rows), size)]


def group_training_samples(samples: Iterable[ProblemInstance]) -> Dict[str, List[ProblemInstance]]:
    grouped: Dict[str, List[ProblemInstance]] = defaultdict(list)
    for sample in samples:
        options = [(option.option_id, option.content) for option in sample.options]
        grouped[_ADMISSION.infer_question_intent(sample.question, options)].append(sample)
    return {intent: grouped.get(intent, []) for intent in INTENT_OUTPUT_RANGES}


def correct_option_text(sample: ProblemInstance) -> str:
    answer = sample.gold_answer.answer_id if sample.gold_answer is not None else ""
    options = {option.option_id: option.content for option in sample.options}
    if answer not in options:
        raise ValueError(f"sample {sample.sample_id} has no correct option text")
    return options[answer]


def sample_prompt_row(sample: ProblemInstance) -> Dict[str, Any]:
    return {
        "sample_id": sample.sample_id,
        "question": sample.question,
        "options": [option.content for option in sample.options],
        "correct_option_text": correct_option_text(sample),
    }


def skill_schema_example() -> Dict[str, Any]:
    return {
        "visual_dimensions": ["pin_count", "package_shape"],
        "required_visual_fields": ["pin_count"],
        "applicability_conditions": ["The required fields are visible in the current image."],
        "procedure": ["Observe the current image and compare the visible structure with the current options."],
        "failure_boundaries": ["Required visual fields are unclear."],
        "support_sample_ids": ["sample-1", "sample-2"],
    }


def first_level_prompt(intent: str, samples: Sequence[ProblemInstance]) -> str:
    rows = [sample_prompt_row(sample) for sample in samples]
    return (
        f"[Question Intent]\n{intent}\n"
        f"[Samples In Image Order]\n{json.dumps(rows, ensure_ascii=False)}\n"
        "Induce 2 to 4 reusable visual reasoning skills jointly supported by at least two supplied samples. "
        "Every skill must operate on a future current image and future current options. Do not copy an answer "
        "letter, a sample-specific answer, or a historical image fact. Preserve distinct visual dimensions and "
        "failure boundaries. support_sample_ids must contain only supplied sample IDs. "
        f"Return exactly: {{\"skills\":[{json.dumps(skill_schema_example(), ensure_ascii=False)}]}}"
    )


def second_level_prompt(
    intent: str, provisional_skills: Sequence[Dict[str, Any]], output_range: tuple[int, int],
) -> str:
    minimum, maximum = output_range
    return (
        f"[Question Intent]\n{intent}\n"
        f"[All Provisional Skills]\n{json.dumps(list(provisional_skills), ensure_ascii=False)}\n"
        f"Produce a broad final set of approximately {minimum} to {maximum} reusable skills. Consume all "
        "provisional skills as source material. Merge only true semantic duplicates; retain skills that differ "
        "in visual conditions, required fields, failure boundaries, or reasoning path. Do not collapse the set "
        "into generic templates. Preserve support_sample_ids from the provisional evidence. Do not include skill_id. "
        f"Return exactly: {{\"skills\":[{json.dumps(skill_schema_example(), ensure_ascii=False)}]}}"
    )


def _string_list(payload: Dict[str, Any], field: str) -> List[str]:
    value = payload.get(field)
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list")
    output = [str(item).strip() for item in value if str(item).strip()]
    if not output:
        raise ValueError(f"{field} must not be empty")
    return list(dict.fromkeys(output))


def validate_skill(
    payload: Dict[str, Any], *, intent: str, allowed_sample_ids: set[str],
) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("skill must be an object")
    missing = REQUIRED_SKILL_FIELDS - set(payload)
    if missing:
        raise ValueError(f"missing fields: {sorted(missing)}")
    normalized = {
        "question_intent": intent,
        "visual_dimensions": _string_list(payload, "visual_dimensions"),
        "required_visual_fields": _string_list(payload, "required_visual_fields"),
        "applicability_conditions": _string_list(payload, "applicability_conditions"),
        "procedure": _string_list(payload, "procedure"),
        "failure_boundaries": _string_list(payload, "failure_boundaries"),
        "support_sample_ids": _string_list(payload, "support_sample_ids"),
    }
    support_ids = set(normalized["support_sample_ids"])
    if len(support_ids) < 2:
        raise ValueError("skill must cite at least two support samples")
    if not support_ids <= allowed_sample_ids:
        raise ValueError("support_sample_ids contain samples outside the current induction set")
    leak_text = json.dumps(
        {key: value for key, value in normalized.items() if key != "support_sample_ids"},
        ensure_ascii=False,
    )
    if ANSWER_LEAK_PATTERN.search(leak_text):
        raise ValueError("answer-letter leakage")
    return normalized


def stable_skill_id(skill: Dict[str, Any], *, ordinal: int = 1) -> str:
    identity = {
        "question_intent": skill["question_intent"],
        "visual_dimensions": skill["visual_dimensions"],
        "applicability_conditions": skill["applicability_conditions"],
        "procedure": skill["procedure"],
    }
    digest = hashlib.sha256(
        json.dumps(identity, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    suffix = f"-{ordinal:02d}" if ordinal > 1 else ""
    return f"simple-{skill['question_intent'].replace('_', '-')}-{digest}{suffix}"


def assign_stable_ids(skills: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    seen = Counter()
    for skill in skills:
        base_id = stable_skill_id(skill)
        seen[base_id] += 1
        row = dict(skill)
        row["skill_id"] = stable_skill_id(skill, ordinal=seen[base_id])
        output.append(row)
    return output


def duplicate_diagnostics(skills: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    exact_groups: Dict[str, List[str]] = defaultdict(list)
    for skill in skills:
        exact_groups[normalize_text(skill.get("procedure"))].append(str(skill["skill_id"]))
    exact = [ids for ids in exact_groups.values() if len(ids) > 1]
    similar = []
    for index, left in enumerate(skills):
        for right in skills[index + 1:]:
            score = jaccard(left.get("procedure"), right.get("procedure"))
            if score >= 0.85:
                similar.append({
                    "left": left["skill_id"], "right": right["skill_id"],
                    "procedure_jaccard": score,
                })
    return {"exact_procedure_groups": exact, "high_similarity_pairs": similar}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in rows),
        encoding="utf-8",
    )


def append_trace(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def _parse_valid_skills(
    payload: Dict[str, Any], *, intent: str, allowed_sample_ids: set[str],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    raw_skills = payload.get("skills", []) if isinstance(payload, dict) else []
    accepted = []
    rejected = []
    for index, raw in enumerate(raw_skills):
        try:
            accepted.append(validate_skill(raw, intent=intent, allowed_sample_ids=allowed_sample_ids))
        except ValueError as error:
            rejected.append({"index": index, "reason": str(error), "payload": raw})
    return accepted, rejected


def build(settings: BuildSettings, *, client: Any | None = None) -> SkillBankArtifact:
    samples = filter_samples(
        load_manifest(settings.manifest), split="train", task="task2",
        question_type="choice", limit=settings.train_limit,
    )
    grouped = group_training_samples(samples)
    if settings.intent_filter:
        if settings.intent_filter not in grouped:
            raise ValueError(f"unknown intent_filter: {settings.intent_filter}")
        grouped = {settings.intent_filter: grouped[settings.intent_filter]}
    expected_ids = {sample.sample_id for rows in grouped.values() for sample in rows}
    grouped_ids = [sample.sample_id for rows in grouped.values() for sample in rows]
    if len(grouped_ids) != len(set(grouped_ids)) or set(grouped_ids) != expected_ids:
        raise ValueError("question-intent partition must cover every train sample exactly once")
    if client is None:
        client = OpenRouterVLM(
            model=settings.model, image_root=settings.image_root,
            timeout=240,
        )
    settings.trace_out.parent.mkdir(parents=True, exist_ok=True)
    settings.trace_out.write_text("", encoding="utf-8")

    provisional: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    batch_count = 0
    for intent, intent_samples in grouped.items():
        for batch_index, batch in enumerate(chunked(intent_samples, settings.batch_size), 1):
            batch_count += 1
            prompt = first_level_prompt(intent, batch)
            response = client.json(
                prompt=prompt,
                repair_prompt=prompt + "\nRETRY: Return one compact JSON object only.",
                system=SYSTEM_INDUCTION,
                image_paths=[next((asset.uri for asset in sample.media_assets), "") for sample in batch],
                max_tokens=settings.first_level_max_tokens,
                required_keys={"skills"},
            )
            batch_ids = {sample.sample_id for sample in batch}
            accepted_rows, rejected_rows = _parse_valid_skills(
                response.payload, intent=intent, allowed_sample_ids=batch_ids,
            )
            for ordinal, row in enumerate(accepted_rows, 1):
                row["provisional_id"] = f"{intent}-batch-{batch_index:02d}-skill-{ordinal:02d}"
                row["source_batch"] = batch_index
            provisional.extend(accepted_rows)
            rejected.extend({"level": "provisional", "intent": intent, "batch": batch_index, **row} for row in rejected_rows)
            append_trace(settings.trace_out, {
                "level": "provisional", "intent": intent, "batch": batch_index,
                "sample_ids": sorted(batch_ids), "accepted": accepted_rows,
                "rejected": rejected_rows, "retried": bool(getattr(response, "retried", False)),
            })
            _write_jsonl(settings.provisional_out, provisional)

    final_without_ids: List[Dict[str, Any]] = []
    final_counts: Dict[str, int] = {}
    for intent, intent_samples in grouped.items():
        intent_provisional = [row for row in provisional if row["question_intent"] == intent]
        if not intent_provisional:
            append_trace(settings.trace_out, {
                "level": "final", "intent": intent, "error": "no_valid_provisional_skills",
            })
            final_counts[intent] = 0
            continue
        prompt = second_level_prompt(intent, intent_provisional, INTENT_OUTPUT_RANGES[intent])
        response = client.json(
            prompt=prompt,
            repair_prompt=prompt + "\nRETRY: Return one compact JSON object only.",
            system=SYSTEM_INDUCTION,
            image_paths=[],
            max_tokens=settings.second_level_max_tokens,
            required_keys={"skills"},
        )
        allowed_ids = {
            sample_id
            for row in intent_provisional
            for sample_id in row["support_sample_ids"]
        }
        accepted_rows, rejected_rows = _parse_valid_skills(
            response.payload, intent=intent, allowed_sample_ids=allowed_ids,
        )
        final_without_ids.extend(accepted_rows)
        final_counts[intent] = len(accepted_rows)
        rejected.extend({"level": "final", "intent": intent, **row} for row in rejected_rows)
        expected_minimum, expected_maximum = INTENT_OUTPUT_RANGES[intent]
        append_trace(settings.trace_out, {
            "level": "final", "intent": intent,
            "provisional_count": len(intent_provisional), "accepted": accepted_rows,
            "rejected": rejected_rows, "recommended_range": [expected_minimum, expected_maximum],
            "outside_recommended_range": not expected_minimum <= len(accepted_rows) <= expected_maximum,
            "retried": bool(getattr(response, "retried", False)),
        })

    final_skills = assign_stable_ids(final_without_ids)
    duplicates = duplicate_diagnostics(final_skills)
    sample_coverage = Counter(
        sample_id for skill in final_skills for sample_id in skill["support_sample_ids"]
    )
    coverage = {
        "train_sample_count": len(expected_ids),
        "partition_counts": {intent: len(rows) for intent, rows in grouped.items()},
        "first_level_batch_count": batch_count,
        "samples_referenced_by_final_skills": len(sample_coverage),
        "unreferenced_sample_ids": sorted(expected_ids - set(sample_coverage)),
        "reference_count_by_sample": dict(sorted(sample_coverage.items())),
    }
    stats = client.call_stats() if hasattr(client, "call_stats") else {}
    summary = {
        "train_samples": len(expected_ids),
        "intent_distribution": coverage["partition_counts"],
        "first_level_batches": batch_count,
        "expected_first_level_batches": sum(
            math.ceil(len(rows) / settings.batch_size) for rows in grouped.values()
        ),
        "provisional_skill_count": len(provisional),
        "final_skill_count": len(final_skills),
        "final_skill_count_by_intent": final_counts,
        "rejected_schema_count": len(rejected),
        "duplicate_diagnostics": {
            "exact_procedure_group_count": len(duplicates["exact_procedure_groups"]),
            "high_similarity_pair_count": len(duplicates["high_similarity_pairs"]),
        },
        "llm_calls": stats,
    }
    artifact = SkillBankArtifact(
        schema_version="1.0",
        builder_id=BUILDER_ID,
        builder_version=BUILDER_VERSION,
        task="task2",
        source_manifest_hash=hashlib.sha256(settings.manifest.read_bytes()).hexdigest(),
        build_config={
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(settings).items()
        },
        skills=final_skills,
        validation_summary=summary,
        provenance={
            "provisional_path": str(settings.provisional_out),
            "trace_path": str(settings.trace_out),
            "coverage_path": str(settings.coverage_out),
            "duplicate_report_path": str(settings.duplicate_report_out),
        },
    )
    _write_json(settings.out, artifact.to_payload())
    _write_json(settings.coverage_out, coverage)
    _write_json(settings.duplicate_report_out, duplicates)
    return artifact
