#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eviscale.adapters.registry import create_adapter
from eviscale.config import EviScaleConfig, SamplingConfig, SamplingParameters
from eviscale.contracts import (
    AdmissionResult,
    AdmittedExperience,
    ExperienceRecord,
    InferenceInput,
    SourceHypothesis,
)
from eviscale.pipeline import EviScalePipeline
from eviscale.runtime import (
    MemoryExperienceStore,
    SkillBankStore,
    apply_representation_cache,
    load_representation_cache,
)
from eviscale.vlm_client import OpenRouterVLM


PAPER_SEEDS = (213, 313, 413, 613, 713)
PAPER_CONDITIONS = (
    "raw_gate_on",
    "raw_gate_off",
    "skill_gate_on",
    "skill_gate_off",
)


class NullWriter:
    def write_trace(self, payload):
        del payload

    def write_report(self, payload):
        del payload


class EmptyStore:
    def list_for(self, query):
        del query
        return ()


def _rows(path: Path) -> Iterable[dict[str, Any]]:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if isinstance(payload, dict):
            yield payload


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def admit_raw_without_gate(
    *,
    policy: Any,
    query: InferenceInput,
    experiences: Sequence[ExperienceRecord],
    audit_feedback: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    retrieved = list(
        policy.admit(
            query,
            experiences,
            **({"audit_feedback": audit_feedback} if audit_feedback else {}),
        )
    )
    if not retrieved:
        return {
            "admitted": [],
            "audits": {},
            "diagnostics": {
                "gate_enabled": False,
                "retrieved_count": 0,
                "selected_sample_id": None,
            },
        }
    selected = retrieved[0]
    historical = selected.experience.problem
    metadata = dict(selected.metadata)
    metadata.update({
        "gate_bypassed": True,
        "raw_retrieval_rank": 1,
        "prompt_payload": {
            "historical_question": historical.question,
            "visual_signature": dict(
                historical.metadata.get("visual_signature") or {}
            ),
            "raw_transfer_used": True,
            "blocked_fields": [],
            "partial_fields": [],
        },
    })
    admitted = AdmittedExperience(
        experience=selected.experience,
        criteria=selected.criteria,
        score=selected.score,
        metadata=metadata,
    )
    return {
        "admitted": [admitted],
        "audits": {},
        "diagnostics": {
            "gate_enabled": False,
            "retrieved_count": len(retrieved),
            "selected_sample_id": historical.sample_id,
            "selection_rule": "top_retrieval_without_gate",
        },
    }


def admit_skills_without_gate(
    *,
    policy: Any,
    query: InferenceInput,
    skills: Sequence[Mapping[str, Any]],
    retrieval_top_k: int,
    admitted_limit: int,
    audit_feedback: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    options = [(option.option_id, option.content) for option in query.options]
    signature = dict(query.metadata.get("visual_signature") or {})
    retrieved = policy.retrieve_skill_cards(
        {"skills": [dict(row) for row in skills]},
        signature,
        top_k=retrieval_top_k,
        question=query.question,
        options=options,
        audit_feedback=audit_feedback,
    )
    admitted = []
    for card in retrieved[:admitted_limit]:
        row = dict(card)
        row.update({
            "admission_mode": "GATE_BYPASSED",
            "gate_bypassed": True,
        })
        admitted.append(row)
    return {
        "admitted": admitted,
        "audits": {},
        "diagnostics": {
            "gate_enabled": False,
            "retrieved_count": len(retrieved),
            "retrieved_skill_ids": [
                str(row.get("skill_id") or "") for row in retrieved
            ],
            "admitted_count": len(admitted),
            "admitted_skill_ids": [
                str(row.get("skill_id") or "") for row in admitted
            ],
            "selection_rule": "top_retrieval_without_gate",
        },
    }


def summarize_route_rows(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, int | float]:
    sample_count = len(rows)
    active = [row for row in rows if row.get("answer") is not None]
    correct_count = sum(
        str(row.get("answer") or "") == str(row.get("gold") or "")
        for row in rows
    )
    active_correct = sum(
        str(row.get("answer") or "") == str(row.get("gold") or "")
        for row in active
    )
    return {
        "sample_count": sample_count,
        "active_count": len(active),
        "coverage": len(active) / sample_count if sample_count else 0.0,
        "correct_count": correct_count,
        "candidate_accuracy": correct_count / sample_count if sample_count else 0.0,
        "active_accuracy": active_correct / len(active) if active else 0.0,
    }


class RouteCandidatePipeline(EviScalePipeline):
    def generate_route_candidate(
        self,
        *,
        route: str,
        query: InferenceInput,
        admission: AdmissionResult,
    ) -> SourceHypothesis:
        if route == "skill" and not admission.admitted_skills:
            return SourceHypothesis(
                "skill",
                None,
                abstain=True,
                diagnostics=["no_admitted_skills"],
            )
        return self._source_grounded_for_source(
            route,
            query,
            admission,
            raw_payload=self._raw_prompt_payload(admission),
            skill_payload=list(admission.admitted_skills)[:3],
            audit_feedback=None,
            excluded_answer_ids=set(),
        )


def _route_sampling(
    route: str,
    seed: int,
    *,
    base: SamplingConfig,
    temperature: float,
    top_p: float,
) -> SamplingConfig:
    parameters = SamplingParameters(temperature, top_p, seed)
    return replace(base, **{f"{route}_shg": parameters})


def _admission_result(
    *,
    route: str,
    payload: Mapping[str, Any],
) -> AdmissionResult:
    if route == "raw":
        return AdmissionResult(
            raw_experiences=list(payload.get("admitted", [])),
            admitted_skills=[],
            audits={"raw": dict(payload.get("audits", {}))},
            diagnostics={"raw": dict(payload.get("diagnostics", {}))},
        )
    return AdmissionResult(
        raw_experiences=[],
        admitted_skills=list(payload.get("admitted", [])),
        audits={"skill": dict(payload.get("audits", {}))},
        diagnostics={"skill": dict(payload.get("diagnostics", {}))},
    )


def _completed_ids(path: Path) -> set[str]:
    return {
        str(row.get("sample_id") or "")
        for row in _rows(path)
        if row.get("sample_id")
    }


def _run_condition(
    *,
    adapter: Any,
    eval_problems: Sequence[Any],
    experiences: Sequence[ExperienceRecord],
    skills: Sequence[Mapping[str, Any]],
    image_root: Path,
    output_dir: Path,
    model: str,
    route: str,
    gate_enabled: bool,
    seed: int,
    retrieval_top_k: int,
    admitted_limit: int,
    base_sampling: SamplingConfig,
    source_temperature: float,
    source_top_p: float,
    resume: bool,
) -> dict[str, Any]:
    records_path = output_dir / "records.jsonl"
    failures_path = output_dir / "failures.jsonl"
    if output_dir.exists() and not resume:
        raise ValueError(f"condition output exists; use --resume: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    completed = _completed_ids(records_path) if resume else set()
    client = OpenRouterVLM(model=model, image_root=image_root)
    pipeline = RouteCandidatePipeline(
        adapter=adapter,
        client=client,
        experience_store=MemoryExperienceStore(experiences),
        skill_store=EmptyStore(),
        artifact_writer=NullWriter(),
        config=EviScaleConfig(
            model=model,
            max_audit_rounds=1,
            skill_retrieval_top_k=retrieval_top_k,
            max_admitted_skills=admitted_limit,
            sampling=_route_sampling(
                route,
                seed,
                base=base_sampling,
                temperature=source_temperature,
                top_p=source_top_p,
            ),
        ),
    )
    policy = adapter.admission_policy
    for problem in eval_problems:
        if problem.sample_id in completed:
            continue
        query = problem.to_inference_input()
        try:
            if route == "raw":
                payload = (
                    policy.admit_raw(query, experiences)
                    if gate_enabled
                    else admit_raw_without_gate(
                        policy=policy,
                        query=query,
                        experiences=experiences,
                    )
                )
            else:
                payload = (
                    policy.admit_skills(query, skills)
                    if gate_enabled
                    else admit_skills_without_gate(
                        policy=policy,
                        query=query,
                        skills=skills,
                        retrieval_top_k=retrieval_top_k,
                        admitted_limit=admitted_limit,
                    )
                )
            admission = _admission_result(route=route, payload=payload)
            hypothesis = pipeline.generate_route_candidate(
                route=route,
                query=query,
                admission=admission,
            )
            answer = (
                hypothesis.locked_answer.answer_id
                if hypothesis.locked_answer is not None and not hypothesis.abstain
                else None
            )
            _append_jsonl(records_path, {
                "sample_id": problem.sample_id,
                "gold": (
                    problem.gold_answer.answer_id
                    if problem.gold_answer is not None
                    else None
                ),
                "answer": answer,
                "route": route,
                "gate_enabled": gate_enabled,
                "seed": seed,
                "admission": {
                    "audits": admission.audits,
                    "diagnostics": admission.diagnostics,
                },
                "hypothesis": hypothesis.to_dict(),
            })
        except Exception as error:
            _append_jsonl(failures_path, {
                "sample_id": problem.sample_id,
                "route": route,
                "gate_enabled": gate_enabled,
                "seed": seed,
                "error_type": type(error).__name__,
                "error": str(error),
            })
    rows = list(_rows(records_path))
    failures = list(_rows(failures_path))
    report = {
        "route": route,
        "gate_enabled": gate_enabled,
        "seed": seed,
        **summarize_route_rows(rows),
        "failure_count": len(failures),
        "model": model,
        "llm_calls": client.call_stats(),
    }
    _write_json(output_dir / "report.json", report)
    return report


def _load_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("experiment config must be a mapping")
    if tuple(int(seed) for seed in payload.get("seeds", ())) != PAPER_SEEDS:
        raise ValueError("config must use the five paper seeds")
    if tuple(str(row) for row in payload.get("conditions", ())) != PAPER_CONDITIONS:
        raise ValueError("config conditions do not match the paper ablation")
    return payload


def _prepare_inputs(
    *,
    manifest: Path,
    signature_cache: Path,
    skill_bank: Path,
    train_limit: int,
):
    adapter = create_adapter("pcb_bench.task2")
    problems = list(adapter.dataset_codec.load(manifest))
    cache = load_representation_cache(
        signature_cache,
        adapter_id=adapter.identity,
        adapter_version=str(adapter.version),
        schema_version="default",
    )
    problems = apply_representation_cache(
        problems,
        cache,
        adapter_id=adapter.identity,
        adapter_version=str(adapter.version),
        schema_version="default",
    )
    train = [problem for problem in problems if problem.split == "train"][:train_limit]
    evaluation = [problem for problem in problems if problem.split in {"val", "test"}]
    experiences = [
        ExperienceRecord(
            experience_id=problem.sample_id,
            problem=problem.to_inference_input(),
            answer=problem.gold_answer,
        )
        for problem in train
        if problem.gold_answer is not None
    ]
    skill_store = SkillBankStore(skill_bank)
    skills = list(skill_store.list_for(evaluation[0].to_inference_input()))
    return adapter, evaluation, experiences, skills


def main(argv: Sequence[str] | None = None) -> int:
    default_config = Path(__file__).resolve().parents[1] / "configs" / "experiment.yaml"
    parser = argparse.ArgumentParser(
        description="Run Raw and Skill route candidate accuracy with admission gates on/off."
    )
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--skill-bank", type=Path, required=True)
    parser.add_argument("--signature-cache", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-limit", type=int, default=170)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    config = _load_config(args.config)
    sampling_config = config.get("sampling")
    if not isinstance(sampling_config, Mapping):
        parser.error("sampling must be a mapping")
    gate_sampling = sampling_config.get("ea_gate")
    source_sampling = sampling_config.get("source_shg")
    if not isinstance(gate_sampling, Mapping) or not isinstance(
        source_sampling, Mapping
    ):
        parser.error("sampling requires ea_gate and source_shg mappings")
    base_sampling = SamplingConfig.from_mapping({"ea_gate": gate_sampling})
    adapter, evaluation, experiences, skills = _prepare_inputs(
        manifest=args.manifest,
        signature_cache=args.signature_cache,
        skill_bank=args.skill_bank,
        train_limit=args.train_limit,
    )
    reports = []
    for seed in PAPER_SEEDS:
        for condition in PAPER_CONDITIONS:
            route, gate_state = condition.split("_gate_")
            reports.append(_run_condition(
                adapter=adapter,
                eval_problems=evaluation,
                experiences=experiences,
                skills=skills,
                image_root=args.image_root,
                output_dir=args.out_dir / f"seed_{seed}" / condition,
                model=str(config["model"]),
                route=route,
                gate_enabled=gate_state == "on",
                seed=seed,
                retrieval_top_k=int(config["skill_retrieval_top_k"]),
                admitted_limit=int(config["max_admitted_skills"]),
                base_sampling=base_sampling,
                source_temperature=float(source_sampling["temperature"]),
                source_top_p=float(source_sampling["top_p"]),
                resume=args.resume,
            ))
    _write_json(args.out_dir / "report.json", {
        "experiment": "source_admission_gate_ablation",
        "manifest": str(args.manifest),
        "manifest_sha256": _sha256(args.manifest),
        "conditions": reports,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
