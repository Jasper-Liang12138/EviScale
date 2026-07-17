#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pcb_aha.adapters.task2 import filter_samples, load_manifest
from pcb_aha.adapters.task2 import legacy_prompts as prompts
from pcb_aha.adapters.task2.hypotheses import (
    SkillCandidateValidationError,
    request_baseline,
    request_raw,
    request_skill,
)
from pcb_aha.contracts import (
    AdmissionMode,
    FailureBoundaryStatus,
    GateDecision,
    ProblemInstance,
)
from pcb_aha.adapters.task2.contracts import SkillAdmissionAudit, SkillKind
from .grouping import (
    build_induction_groups,
    build_primitive_rows,
    stable_skill_id,
)
from .builder import (
    DECISION_INTENTS,
    VISUAL_PRIMITIVE_TYPES,
    PrimitiveSkillMetrics,
    build_v42_bank_payload,
    compute_decision_metrics,
    decision_program_template,
    infer_question_intent,
    validate_decision_skill,
    validate_visual_primitive,
)
from pcb_aha.adapters.task2.admission import Task2AdmissionPolicy
from pcb_aha.vlm_client import OpenRouterVLM


_ADMISSION = Task2AdmissionPolicy()
filter_visual_case = _ADMISSION.filter_visual_case
retrieve_visual_case = _ADMISSION.retrieve_visual_case


def _options(sample: ProblemInstance):
    return [(option.option_id, option.content) for option in sample.options]


def _answer_id(sample: ProblemInstance) -> str:
    return sample.gold_answer.answer_id if sample.gold_answer is not None else ""


def _image_path(sample: ProblemInstance) -> str:
    return next((asset.uri for asset in sample.media_assets), "")


SYSTEM_INDUCTION = (
    "You induce reusable PCB visual primitives from train images. "
    "Never memorize answers or option letters. Return only JSON."
)
SYSTEM_APPLICABILITY = (
    "You audit a PCB reasoning procedure against each current image independently. "
    "Do not answer the questions. Return only JSON."
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Build Oracle-oriented Task2 Skill Bank v4.2 from train samples only."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--training-signature-cache", type=Path, required=True)
    parser.add_argument("--baseline-raw-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace-out", type=Path, required=True)
    parser.add_argument("--legacy-bank", type=Path, required=True)
    parser.add_argument(
        "--image-root",
        type=Path,
        default=Path("Task2-Image-Text-QA_and_CQ_evaluation"),
    )
    parser.add_argument("--model", default="qwen/qwen3-vl-30b-a3b-instruct")
    parser.add_argument("--train-limit", type=int, default=170)
    parser.add_argument("--candidate-max-tokens", type=int, default=1200)
    parser.add_argument("--gate-max-tokens", type=int, default=1000)
    parser.add_argument("--induction-max-tokens", type=int, default=1800)
    parser.add_argument("--max-primitive-groups", type=int, default=0)
    parser.add_argument("--max-heldout-per-intent", type=int, default=0)
    return parser.parse_args(argv)


def load_jsonl_map(path: Path, *, key: str = "sample_id") -> Dict[str, Dict[str, Any]]:
    output: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return output
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row_key = str(row.get(key) or "")
        if row_key:
            output[row_key] = row
    return output


def save_jsonl_map(path: Path, rows: Mapping[str, Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows.values()),
        encoding="utf-8",
    )


def append_trace(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def ensure_training_signatures(
    samples: Iterable[ProblemInstance],
    signatures: Dict[str, Dict[str, Any]],
    client: OpenRouterVLM,
    *,
    cache_path: Path,
    max_tokens: int,
) -> None:
    required = {
        "package_shape",
        "pin_count",
        "pin_layout",
        "orientation",
        "component_form_factor",
        "salient_features",
        "relational_structure",
        "routing_pattern",
        "target_concept",
        "target_application",
    }
    for index, sample in enumerate(samples, 1):
        if sample.sample_id in signatures:
            continue
        prompt = prompts.training_skill_signature(
            sample.question, _options(sample), _answer_id(sample)
        )
        response = client.json(
            prompt=prompt,
            repair_prompt=prompts.compact_retry(prompt),
            system=prompts.SYSTEM_SIGNATURE,
            image_paths=[_image_path(sample)],
            max_tokens=max_tokens,
            required_keys=required,
        )
        signatures[sample.sample_id] = {
            "sample_id": sample.sample_id,
            "visual_signature": response.payload,
        }
        save_jsonl_map(cache_path, signatures)
        print(f"[signature] {index} {sample.sample_id}", flush=True)


def _signature_payload(signatures: Mapping[str, Dict[str, Any]], sample_id: str) -> Dict[str, Any]:
    row = signatures.get(sample_id, {})
    signature = row.get("visual_signature") if isinstance(row, dict) else None
    return signature if isinstance(signature, dict) else {}


def ensure_baseline_raw_cache(
    samples: Sequence[ProblemInstance],
    signatures: Mapping[str, Dict[str, Any]],
    cache: Dict[str, Dict[str, Any]],
    client: OpenRouterVLM,
    *,
    cache_path: Path,
    candidate_max_tokens: int,
    gate_max_tokens: int,
) -> None:
    plain_signatures = {
        sample_id: _signature_payload(signatures, sample_id)
        for sample_id in signatures
    }
    for index, sample in enumerate(samples, 1):
        if sample.sample_id in cache:
            continue
        exemplar, raw_case = retrieve_visual_case(sample, samples, plain_signatures)
        if exemplar is None or raw_case is None:
            filtered_case = filter_visual_case(
                {},
                {
                    "transfer_decision": "fallback",
                    "same_question_intent": "no",
                    "same_visual_pattern": "no",
                    "same_option_semantics": "no",
                },
            )
            raw_audit = {"reason": "no_case"}
        else:
            audit_prompt = prompts.raw_transfer_audit(sample.question, _options(sample), raw_case)
            raw_audit = client.json(
                prompt=audit_prompt,
                repair_prompt=prompts.compact_retry(audit_prompt),
                system=prompts.SYSTEM_GATE,
                image_paths=[_image_path(sample), _image_path(exemplar)],
                max_tokens=gate_max_tokens,
                required_keys={
                    "same_question_intent",
                    "same_visual_pattern",
                    "same_option_semantics",
                    "transfer_decision",
                },
            ).payload
            filtered_case = filter_visual_case(raw_case, raw_audit)
        baseline = request_baseline(client, sample, max_tokens=candidate_max_tokens)
        raw = request_raw(
            client,
            sample,
            exemplar,
            filtered_case,
            max_tokens=candidate_max_tokens,
        )
        cache[sample.sample_id] = {
            "sample_id": sample.sample_id,
            "gold": _answer_id(sample),
            "baseline": baseline.to_dict(),
            "raw": raw.to_dict(),
            "raw_transfer_audit": raw_audit,
        }
        save_jsonl_map(cache_path, cache)
        print(f"[candidate-cache] {index}/{len(samples)} {sample.sample_id}", flush=True)


def _applicability_prompt(skill: Dict[str, Any], examples: Sequence[Dict[str, Any]]) -> str:
    return (
        f"[Skill]\n{json.dumps(skill, ensure_ascii=False)}\n"
        f"[Samples In Image Order]\n{json.dumps(examples, ensure_ascii=False)}\n"
        "Audit every sample. applicable means the current image and question satisfy the procedure's "
        "input requirements without triggering a failure boundary. Do not answer. "
        "Return exactly one compact object: {\"results\":[{\"sample_id\":\"...\",\"applicable\":true}]}"
    )


def audit_applicability(
    client: OpenRouterVLM,
    skill: Dict[str, Any],
    samples: Sequence[ProblemInstance],
    expected: Mapping[str, str],
    signatures: Mapping[str, Dict[str, Any]],
    *,
    max_tokens: int,
) -> Dict[str, bool]:
    output: Dict[str, bool] = {}
    for start in range(0, len(samples), 4):
        chunk = samples[start : start + 4]
        examples = [
            {
                "sample_id": sample.sample_id,
                "question": sample.question,
                "options": sample.options,
                "visual_signature": _signature_payload(signatures, sample.sample_id),
            }
            for sample in chunk
        ]
        prompt = _applicability_prompt(skill, examples)
        payload = client.json(
            prompt=prompt,
            repair_prompt=prompts.compact_retry(prompt),
            system=SYSTEM_APPLICABILITY,
            image_paths=[_image_path(sample) for sample in chunk],
            max_tokens=max_tokens,
            required_keys={"results"},
        ).payload
        by_id = {
            str(row.get("sample_id")): bool(row.get("applicable"))
            for row in payload.get("results", [])
            if isinstance(row, dict)
        }
        for sample in chunk:
            output[sample.sample_id] = by_id.get(sample.sample_id, False)
    return output


def _normal_audit(skill_id: str, intent: str) -> SkillAdmissionAudit:
    return SkillAdmissionAudit(
        skill_id=skill_id,
        gate_decision=GateDecision.APPLICABLE,
        failure_boundary_status=FailureBoundaryStatus.CLEAR,
        matched_visual_fields=[],
        question_relevance="yes",
        required_evidence_present="yes",
        schema_match_score=1.0,
        option_mapping_possible="yes",
        gate_reason=f"train held-out validation for {intent}",
        visual_pattern_match="yes",
        admission_mode=AdmissionMode.NORMAL,
        skill_kind=SkillKind.DECISION_PROGRAM,
    )


def build_decision_programs(
    samples: Sequence[ProblemInstance],
    signatures: Mapping[str, Dict[str, Any]],
    candidate_cache: Mapping[str, Dict[str, Any]],
    client: OpenRouterVLM,
    *,
    candidate_max_tokens: int,
    gate_max_tokens: int,
    max_heldout_per_intent: int,
    trace_path: Path,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    by_intent = {
        intent: [sample for sample in samples if infer_question_intent(sample.question, sample.options) == intent]
        for intent in DECISION_INTENTS
    }
    for intent in DECISION_INTENTS:
        positives = by_intent[intent]
        if max_heldout_per_intent:
            positives = positives[:max_heldout_per_intent]
        negatives = [
            sample for sample in samples
            if infer_question_intent(sample.question, sample.options) != intent
        ][: max(2, min(8, len(positives)))]
        metadata = decision_program_template(intent)
        skill_id = f"v42-decision-{intent.replace('_', '-')}"
        metadata["visual_pattern"] = {
            "observable_fields": [
                "package_shape",
                "pin_count",
                "pin_layout",
                "orientation",
                "component_form_factor",
                "salient_features",
                "relational_structure",
                "routing_pattern",
            ]
        }
        card = {
            "skill_id": skill_id,
            "skill_kind": SkillKind.DECISION_PROGRAM.value,
            "metadata": metadata,
        }
        audit_samples = positives + negatives
        expected = {
            sample.sample_id: "POSITIVE" if sample in positives else "NEGATIVE"
            for sample in audit_samples
        }
        applicability = audit_applicability(
            client,
            metadata,
            audit_samples,
            expected,
            signatures,
            max_tokens=gate_max_tokens,
        ) if audit_samples else {}
        records = []
        candidate_errors = []
        for index, sample in enumerate(positives, 1):
            skill_card = {
                **metadata,
                "skill_id": skill_id,
                "skill_kind": SkillKind.DECISION_PROGRAM.value,
                "admission_mode": AdmissionMode.NORMAL.value,
            }
            cached = candidate_cache[sample.sample_id]
            try:
                skill_candidate = request_skill(
                    client,
                    sample,
                    [skill_card],
                    [_normal_audit(skill_id, intent)],
                    max_tokens=candidate_max_tokens,
                )
                skill_answer = skill_candidate.locked_answer
                infrastructure_failure = False
            except SkillCandidateValidationError as exc:
                skill_answer = None
                infrastructure_failure = True
                candidate_errors.append({
                    "sample_id": sample.sample_id,
                    "error": str(exc),
                })
            records.append({
                "sample_id": sample.sample_id,
                "gold": _answer_id(sample),
                "skill": skill_answer,
                "baseline": cached["baseline"].get("locked_answer"),
                "raw": cached["raw"].get("locked_answer"),
                "applicable": applicability.get(sample.sample_id, False),
                "infrastructure_failure": infrastructure_failure,
            })
            print(f"[decision:{intent}] {index}/{len(positives)} {sample.sample_id}", flush=True)
        negative_reject_rate = (
            sum(not applicability.get(sample.sample_id, False) for sample in negatives) / len(negatives)
            if negatives else 0.0
        )
        metrics = compute_decision_metrics(records, negative_reject_rate=negative_reject_rate)
        validation = validate_decision_skill(metrics)
        card["validation"] = {
            **asdict(metrics),
            "accepted": validation.accepted,
            "reasons": validation.reasons,
            "heldout_ids": [row["sample_id"] for row in records],
        }
        (accepted if validation.accepted else rejected).append(card)
        append_trace(trace_path, {
            "kind": "DECISION_PROGRAM",
            "intent": intent,
            "skill": card,
            "heldout_records": records,
            "applicability": applicability,
            "candidate_errors": candidate_errors,
        })
    return accepted, rejected


def _primitive_induction_prompt(group: Dict[str, Any], examples: Sequence[Dict[str, Any]]) -> str:
    schema = {
        "visual_pattern": {"observable_fields": [group["primitive_type"]], "invariant": "..."},
        "input_requirements": ["..."],
        "visual_operation": ["observe ...", "compare ..."],
        "intermediate_concept": "visual primitive result",
        "failure_boundary": ["..."],
        "primitive_type": group["primitive_type"],
    }
    return (
        f"[Primitive Group]\n{json.dumps(group, ensure_ascii=False)}\n"
        f"[Train Examples In Image Order]\n{json.dumps(examples, ensure_ascii=False)}\n"
        "The first examples are positives and the rest are hard negatives. Induce one reusable visual "
        "operation. Do not include identities, applications, option mappings, answers, or letters.\n"
        f"Return exactly: {json.dumps(schema, ensure_ascii=False)}"
    )


def build_visual_primitives(
    samples: Sequence[ProblemInstance],
    signatures: Mapping[str, Dict[str, Any]],
    client: OpenRouterVLM,
    *,
    induction_max_tokens: int,
    gate_max_tokens: int,
    max_groups: int,
    trace_path: Path,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    by_id = {sample.sample_id: sample for sample in samples}
    plain_signatures = {
        sample_id: _signature_payload(signatures, sample_id)
        for sample_id in signatures
    }
    rows = [
        row for row in build_primitive_rows(samples, plain_signatures)
        if row.get("primitive_type") in VISUAL_PRIMITIVE_TYPES
    ]
    groups = [
        group for group in build_induction_groups(rows)
        if len(group["positive_ids"]) >= 6 and len(group["hard_negative_ids"]) >= 4
    ]
    if max_groups:
        groups = groups[:max_groups]
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for index, group in enumerate(groups, 1):
        induction_positive = group["positive_ids"][:3]
        induction_negative = group["hard_negative_ids"][:2]
        heldout_positive = group["positive_ids"][3:6]
        heldout_negative = group["hard_negative_ids"][2:4]
        all_ids = induction_positive + induction_negative + heldout_positive + heldout_negative
        if any(sample_id not in by_id for sample_id in all_ids):
            continue
        induction_ids = induction_positive + induction_negative
        examples = [
            {
                "sample_id": sample_id,
                "expected": "POSITIVE" if sample_id in induction_positive else "NEGATIVE",
                "visual_signature": plain_signatures.get(sample_id, {}),
            }
            for sample_id in induction_ids
        ]
        prompt = _primitive_induction_prompt(group, examples)
        metadata = client.json(
            prompt=prompt,
            repair_prompt=prompts.compact_retry(prompt),
            system=SYSTEM_INDUCTION,
            image_paths=[by_id[sample_id].image_path for sample_id in induction_ids],
            max_tokens=induction_max_tokens,
            required_keys={
                "visual_pattern",
                "input_requirements",
                "visual_operation",
                "intermediate_concept",
                "failure_boundary",
                "primitive_type",
            },
        ).payload
        metadata.pop("target_concept", None)
        metadata.pop("target_application", None)
        metadata.pop("correct_option_text", None)
        metadata.pop("answer_letter", None)
        metadata["skill_kind"] = SkillKind.VISUAL_PRIMITIVE.value
        metadata["question_intent"] = group["intent"]
        heldout_samples = [by_id[sample_id] for sample_id in heldout_positive + heldout_negative]
        expected = {
            sample.sample_id: "POSITIVE" if sample.sample_id in heldout_positive else "NEGATIVE"
            for sample in heldout_samples
        }
        applicability = audit_applicability(
            client,
            metadata,
            heldout_samples,
            expected,
            signatures,
            max_tokens=gate_max_tokens,
        )
        heldout_clusters = {
            "::".join(
                str(plain_signatures.get(sample_id, {}).get(field) or "unknown")
                for field in ("package_shape", "pin_count", "component_form_factor")
            )
            for sample_id in heldout_positive
        }
        metrics = PrimitiveSkillMetrics(
            positive_examples=len(heldout_positive),
            hard_negative_examples=len(heldout_negative),
            positive_visual_clusters=len(heldout_clusters),
            positive_applicability=(
                sum(applicability.get(sample_id, False) for sample_id in heldout_positive)
                / len(heldout_positive)
            ),
            negative_reject_rate=(
                sum(not applicability.get(sample_id, False) for sample_id in heldout_negative)
                / len(heldout_negative)
            ),
        )
        validation = validate_visual_primitive(metrics)
        skill_id = stable_skill_id(group).replace("v4-", "v42-", 1)
        card = {
            "skill_id": skill_id,
            "skill_kind": SkillKind.VISUAL_PRIMITIVE.value,
            "metadata": metadata,
            "validation": {
                **asdict(metrics),
                "accepted": validation.accepted,
                "reasons": validation.reasons,
                "positive_ids": heldout_positive,
                "hard_negative_ids": heldout_negative,
            },
        }
        (accepted if validation.accepted else rejected).append(card)
        append_trace(trace_path, {
            "kind": "VISUAL_PRIMITIVE",
            "group_index": index,
            "group": group,
            "skill": card,
            "applicability": applicability,
        })
        print(
            f"[primitive] {index}/{len(groups)} accepted={len(accepted)} "
            f"rejected={len(rejected)} id={skill_id}",
            flush=True,
        )
    return accepted, rejected


def revalidate_legacy_primitives(
    path: Path | None,
    samples: Sequence[ProblemInstance],
    signatures: Mapping[str, Dict[str, Any]],
    client: OpenRouterVLM,
    *,
    gate_max_tokens: int,
    trace_path: Path,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if path is None:
        return [], []
    payload = json.loads(path.read_text(encoding="utf-8"))
    by_id = {sample.sample_id: sample for sample in samples}
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for legacy in payload.get("skills", []):
        validation = legacy.get("validation", {}) if isinstance(legacy, dict) else {}
        positive_ids = list(
            validation.get("positive_example_ids")
            or validation.get("positive_ids")
            or []
        )
        negative_ids = list(
            validation.get("hard_negative_example_ids")
            or validation.get("hard_negative_ids")
            or []
        )
        positive_ids = [sample_id for sample_id in positive_ids if sample_id in by_id][:3]
        negative_ids = [sample_id for sample_id in negative_ids if sample_id in by_id][:2]
        metadata = dict(legacy.get("metadata", {}))
        metadata.pop("target_concept", None)
        metadata.pop("target_application", None)
        metadata["skill_kind"] = SkillKind.VISUAL_PRIMITIVE.value
        if len(positive_ids) < 3 or len(negative_ids) < 2:
            rejected.append({
                **legacy,
                "validation": {
                    "accepted": False,
                    "reasons": ["legacy_card_lacks_train_revalidation_examples"],
                },
            })
            continue
        validation_samples = [by_id[sample_id] for sample_id in positive_ids + negative_ids]
        expected = {
            sample.sample_id: "POSITIVE" if sample.sample_id in positive_ids else "NEGATIVE"
            for sample in validation_samples
        }
        applicability = audit_applicability(
            client,
            metadata,
            validation_samples,
            expected,
            signatures,
            max_tokens=gate_max_tokens,
        )
        clusters = {
            json.dumps(
                {
                    key: _signature_payload(signatures, sample_id).get(key)
                    for key in ("package_shape", "pin_count", "component_form_factor")
                },
                sort_keys=True,
            )
            for sample_id in positive_ids
        }
        metrics = PrimitiveSkillMetrics(
            3,
            2,
            len(clusters),
            sum(applicability.get(sample_id, False) for sample_id in positive_ids) / 3,
            sum(not applicability.get(sample_id, False) for sample_id in negative_ids) / 2,
        )
        result = validate_visual_primitive(metrics)
        card = {
            "skill_id": str(legacy.get("skill_id") or "").replace("v4-", "v42-legacy-", 1),
            "skill_kind": SkillKind.VISUAL_PRIMITIVE.value,
            "metadata": metadata,
            "validation": {
                **asdict(metrics),
                "accepted": result.accepted,
                "reasons": result.reasons,
                "revalidated_from": legacy.get("skill_id"),
            },
        }
        (accepted if result.accepted else rejected).append(card)
        append_trace(trace_path, {"kind": "LEGACY_REVALIDATION", "skill": card})
    return accepted, rejected


def run(args) -> Dict[str, Any]:
    samples = filter_samples(
        load_manifest(args.manifest),
        split="train",
        task="task2",
        question_type="choice",
    )[: args.train_limit]
    client = OpenRouterVLM(model=args.model, image_root=args.image_root)
    signatures = load_jsonl_map(args.training_signature_cache)
    candidate_cache = load_jsonl_map(args.baseline_raw_cache)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.trace_out.parent.mkdir(parents=True, exist_ok=True)
    args.trace_out.write_text("", encoding="utf-8")
    ensure_training_signatures(
        samples,
        signatures,
        client,
        cache_path=args.training_signature_cache,
        max_tokens=args.gate_max_tokens,
    )
    ensure_baseline_raw_cache(
        samples,
        signatures,
        candidate_cache,
        client,
        cache_path=args.baseline_raw_cache,
        candidate_max_tokens=args.candidate_max_tokens,
        gate_max_tokens=args.gate_max_tokens,
    )
    decisions, rejected_decisions = build_decision_programs(
        samples,
        signatures,
        candidate_cache,
        client,
        candidate_max_tokens=args.candidate_max_tokens,
        gate_max_tokens=args.gate_max_tokens,
        max_heldout_per_intent=args.max_heldout_per_intent,
        trace_path=args.trace_out,
    )
    primitives, rejected_primitives = build_visual_primitives(
        samples,
        signatures,
        client,
        induction_max_tokens=args.induction_max_tokens,
        gate_max_tokens=args.gate_max_tokens,
        max_groups=args.max_primitive_groups,
        trace_path=args.trace_out,
    )
    legacy, rejected_legacy = revalidate_legacy_primitives(
        args.legacy_bank,
        samples,
        signatures,
        client,
        gate_max_tokens=args.gate_max_tokens,
        trace_path=args.trace_out,
    )
    bank = build_v42_bank_payload(
        decisions + primitives + legacy,
        rejected=rejected_decisions + rejected_primitives + rejected_legacy,
    )
    bank["build_summary"].update({
        "train_samples": len(samples),
        "decision_programs_accepted": len(decisions),
        "visual_primitives_accepted": len(primitives),
        "legacy_primitives_revalidated": len(legacy),
        "baseline_raw_cache_rows": len(candidate_cache),
        "llm_calls": client.call_stats(),
    })
    args.out.write_text(
        json.dumps(bank, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return bank


def main(argv=None) -> int:
    args = parse_args(argv)
    bank = run(args)
    print(json.dumps(bank["build_summary"], ensure_ascii=False, indent=2))
    print(f"saved bank: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
