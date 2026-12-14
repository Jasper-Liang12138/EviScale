from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eviscale.adapters.registry import create_adapter
from eviscale.config import (
    EviScaleConfig,
    ConcurrencyConfig,
    InputBudgets,
    SamplingConfig,
    TokenBudgets,
)
from eviscale.contracts import (
    AdmissionResult,
    AdmittedExperience,
    AnswerValue,
    ExperienceRecord,
    ProblemInstance,
    TransferCriterion,
)
from eviscale.pipeline import EviScalePipeline
from eviscale.runtime import (
    JsonArtifactWriter,
    MemoryExperienceStore,
    SkillBankStore,
    apply_representation_cache,
    load_representation_cache,
)
from scripts.analysis.exp2_2a_source_heterogeneity import (
    ExperimentOpenRouterVLM,
    _append_jsonl,
    _coverage_vector,
    _load_env,
    _read_jsonl,
    _write_json,
    _write_jsonl,
    bootstrap_rate_ci,
    compute_method_metrics,
    mcnemar_exact,
)


FRESH_C_SLOTS = ("Baseline", "Raw", "Skill")


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"YAML must contain an object: {path}")
    return payload


def _core_config(payload: Mapping[str, Any]) -> EviScaleConfig:
    admission = payload.get("admission") or {}
    adjudication = payload.get("adjudication") or {}
    return EviScaleConfig(
        model=str(payload.get("model") or EviScaleConfig().model),
        skill_retrieval_top_k=int(admission.get("skill_retrieval_top_k", 6)),
        max_admitted_skills=int(admission.get("max_admitted_skills", 3)),
        admit_uncertain=bool(admission.get("admit_uncertain", True)),
        max_audit_rounds=int(adjudication.get("max_audit_rounds", 2)),
        blind_ccea_ids=bool(adjudication.get("blind_ccea_ids", True)),
        token_budgets=TokenBudgets(**(payload.get("token_budgets") or {})),
        input_budgets=InputBudgets(**(payload.get("input_budgets") or {})),
        concurrency=ConcurrencyConfig(**(payload.get("concurrency") or {})),
        sampling=SamplingConfig.from_mapping(payload.get("sampling")),
    )


def _load_problem_sets(
    analysis: Mapping[str, Any],
    core: Mapping[str, Any],
) -> tuple[list[ProblemInstance], dict[str, ProblemInstance]]:
    paths = analysis["paths"]
    adapter = create_adapter(str(analysis.get("task_adapter") or "pcb_bench.task2"))
    problems = list(adapter.dataset_codec.load(Path(paths["manifest"])))
    core_paths = core.get("paths") or {}
    cache = load_representation_cache(
        Path(core_paths["signature_cache"]),
        adapter_id=adapter.identity,
        adapter_version=str(getattr(adapter, "version", "1")),
        schema_version=str(core.get("representation_schema_version") or "default"),
    )
    problems = apply_representation_cache(
        problems,
        cache,
        adapter_id=adapter.identity,
        adapter_version=str(getattr(adapter, "version", "1")),
        schema_version=str(core.get("representation_schema_version") or "default"),
    )
    run = analysis.get("run") or {}
    eval_splits = set(run.get("eval_splits") or ["val", "test"])
    eval_limit = int(run.get("eval_limit") or 100)
    evaluation = [row for row in problems if row.split in eval_splits][:eval_limit]
    return evaluation, {row.sample_id: row for row in problems}


def reconstruct_admission(
    payload: Mapping[str, Any],
    problems_by_id: Mapping[str, ProblemInstance],
) -> AdmissionResult:
    admitted_raw = []
    for row in payload.get("raw_experiences", []):
        if not isinstance(row, Mapping):
            continue
        experience_payload = row.get("experience")
        if not isinstance(experience_payload, Mapping):
            raise ValueError("raw admission is missing its experience")
        experience_id = str(experience_payload.get("experience_id") or "")
        problem = problems_by_id.get(experience_id)
        if problem is None:
            raise ValueError(f"unknown historical experience: {experience_id}")
        answer_payload = experience_payload.get("answer")
        if not isinstance(answer_payload, dict):
            raise ValueError(f"historical answer is missing: {experience_id}")
        experience = ExperienceRecord(
            experience_id=experience_id,
            problem=problem.to_inference_input(),
            answer=AnswerValue.from_dict(answer_payload),
            metadata=dict(experience_payload.get("metadata") or {}),
        )
        criteria = tuple(
            TransferCriterion(
                name=str(criterion.get("name") or ""),
                score=float(criterion.get("score") or 0.0),
                reason=str(criterion.get("reason") or ""),
                metadata=dict(criterion.get("metadata") or {}),
            )
            for criterion in row.get("criteria", [])
            if isinstance(criterion, Mapping)
        )
        admitted_raw.append(AdmittedExperience(
            experience=experience,
            criteria=criteria,
            score=float(row.get("score") or 0.0),
            metadata=dict(row.get("metadata") or {}),
        ))
    return AdmissionResult(
        raw_experiences=admitted_raw,
        admitted_skills=[
            dict(row) for row in payload.get("admitted_skills", [])
            if isinstance(row, Mapping)
        ],
        audits=dict(payload.get("audits") or {}),
        diagnostics=dict(payload.get("diagnostics") or {}),
    )


def final_round_context(trace_row: Mapping[str, Any]) -> tuple[dict[str, Any], set[str]]:
    feedback = dict((trace_row.get("admission") or {}).get("audit_feedback") or {})
    rounds = (trace_row.get("adjudication") or {}).get("audit_rounds") or []
    if not rounds:
        return feedback, set()
    final_round = rounds[-1]
    excluded = {str(row) for row in final_round.get("excluded_answers", [])}
    if len(rounds) > 1:
        feedback["invalidity_audits"] = list(rounds[-2].get("invalid_audits", []))
    return feedback, excluded


def _answer(card: Any) -> str | None:
    if card.abstain or card.locked_answer is None:
        return None
    return card.locked_answer.answer_id


def _stats_delta(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: after.get(key, 0) - before.get(key, 0)
        for key in after
        if isinstance(after.get(key), (int, float))
        and not isinstance(after.get(key), bool)
    }


def _run_sample(
    *,
    pipeline: EviScalePipeline,
    client: ExperimentOpenRouterVLM,
    problem: ProblemInstance,
    source_row: Mapping[str, Any],
    problems_by_id: Mapping[str, ProblemInstance],
) -> tuple[dict[str, Any], dict[str, Any]]:
    admission_payload = source_row.get("admission")
    if not isinstance(admission_payload, Mapping):
        raise ValueError("source trace is missing admission")
    admission = reconstruct_admission(admission_payload, problems_by_id)
    feedback, excluded = final_round_context(source_row)
    before = client.call_stats()
    hypotheses = pipeline._generate_hypotheses(
        problem.to_inference_input(),
        admission,
        audit_feedback=feedback,
        excluded_answer_ids=excluded,
    )
    after = client.call_stats()
    answers = {source.title(): _answer(hypotheses[source]) for source in hypotheses}
    compact = {
        "sample_id": problem.sample_id,
        "answers": {slot: answers[slot] for slot in FRESH_C_SLOTS},
        "excluded_answers": sorted(excluded),
        "audit_feedback_applied": bool(feedback),
        "llm_calls": _stats_delta(before, after),
    }
    details = {
        **compact,
        "hypotheses": {
            source: asdict(hypotheses[source])
            for source in ("baseline", "raw", "skill")
        },
        "frozen_admission_sha256": hashlib.sha256(
            json.dumps(
                admission_payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "shg_parallel": dict(getattr(pipeline, "_last_shg_diagnostics", {})),
    }
    return compact, details


def _successful_map(path: Path) -> dict[str, dict[str, Any]]:
    return {
        str(row["sample_id"]): row
        for row in _read_jsonl(path)
        if row.get("sample_id") and isinstance(row.get("answers"), Mapping)
    }


def _source_map(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["sample_id"]): row for row in _read_jsonl(path)}


def _build_pipeline(
    analysis: Mapping[str, Any],
    core: Mapping[str, Any],
    fresh_dir: Path,
) -> tuple[EviScalePipeline, ExperimentOpenRouterVLM]:
    paths = analysis["paths"]
    core_paths = core.get("paths") or {}
    _load_env(Path(paths["env_file"]))
    adapter = create_adapter(str(analysis.get("task_adapter") or "pcb_bench.task2"))
    config = _core_config(core)
    client = ExperimentOpenRouterVLM(
        model=config.model,
        image_root=Path(paths["image_root"]),
        max_inflight=config.concurrency.max_inflight_vlm_calls,
        image_max_edge=1536,
    )
    pipeline = EviScalePipeline(
        adapter=adapter,
        client=client,
        experience_store=MemoryExperienceStore(()),
        skill_store=SkillBankStore(Path(core_paths["skill_bank"])),
        artifact_writer=JsonArtifactWriter(fresh_dir / "internal"),
        config=config,
    )
    return pipeline, client


def _method_rows(
    base_rows: Sequence[Mapping[str, Any]],
    fresh_rows: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    output = []
    for row in base_rows:
        sample_id = str(row["sample_id"])
        fresh = fresh_rows.get(sample_id)
        if fresh is None:
            continue
        output.append({
            "sample_id": sample_id,
            "gold": row["gold"],
            "methods": {
                "direct_repeat": dict(row["methods"]["direct_repeat"]),
                "prompt_diverse": dict(row["methods"]["prompt_diverse"]),
                "c_frozen": dict(row["methods"]["aha_sources"]),
                "c_fresh": dict(fresh["answers"]),
            },
        })
    return output


def build_fresh_c_report(analysis: Mapping[str, Any]) -> dict[str, Any]:
    artifact_dir = Path(analysis["paths"]["artifact_dir"])
    fresh_dir = artifact_dir / "fresh_c"
    base_rows = _read_jsonl(artifact_dir / "candidate_trace.jsonl")
    fresh_rows = _successful_map(fresh_dir / "candidates.jsonl")
    rows = _method_rows(base_rows, fresh_rows)
    if len(rows) != 100:
        raise ValueError(f"fresh C report requires 100 samples; found {len(rows)}")
    slots = {
        "direct_repeat": ("D1", "D2", "D3"),
        "prompt_diverse": ("P1", "P2", "P3"),
        "c_frozen": FRESH_C_SLOTS,
        "c_fresh": FRESH_C_SLOTS,
    }
    metrics = {}
    for method, method_slots in slots.items():
        values = compute_method_metrics(
            [
                {"gold": row["gold"], "answers": row["methods"][method]}
                for row in rows
            ],
            slots=method_slots,
        )
        values["coverage_bootstrap_95ci"] = bootstrap_rate_ci(
            _coverage_vector(rows, method)
        )
        metrics[method] = values
    comparisons = {
        f"{left}__c_fresh": mcnemar_exact(
            _coverage_vector(rows, left), _coverage_vector(rows, "c_fresh")
        )
        for left in ("direct_repeat", "prompt_diverse", "c_frozen")
    }
    source_changes = {
        slot: sum(
            row["methods"]["c_frozen"][slot]
            != row["methods"]["c_fresh"][slot]
            for row in rows
        )
        for slot in FRESH_C_SLOTS
    }
    report = {
        "experiment": "exp2_2a_fresh_c_rerun",
        "sample_count": len(rows),
        "metrics": metrics,
        "coverage_mcnemar": comparisons,
        "answer_changes_frozen_to_fresh": source_changes,
        "llm_calls": (
            json.loads((fresh_dir / "call_stats.json").read_text(encoding="utf-8"))
            if (fresh_dir / "call_stats.json").exists() else {}
        ),
    }
    _write_jsonl(fresh_dir / "comparison_trace.jsonl", rows)
    _write_json(fresh_dir / "metrics.json", report)
    labels = {
        "direct_repeat": "A: Repeated Direct",
        "prompt_diverse": "B: Prompt-Diverse Direct",
        "c_frozen": "C-old: Frozen EviScale Sources",
        "c_fresh": "C-new: Fresh EviScale Sources",
    }
    lines = [
        "# 实验 2-2A：C 同批次重跑",
        "",
        "固定复用原 trace 的 EA admission，只重新执行 Baseline、Raw、Skill SHG。",
        "不运行 EA、Evidence Fusion、Clause Verifier 或 CCEA。",
        "",
        "| 方法 | Coverage | 95% CI | Unique-Correct | Error Corr. | Diversity |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method, values in metrics.items():
        interval = values["coverage_bootstrap_95ci"]
        lines.append(
            f"| {labels[method]} | {values['candidate_coverage']:.2%} | "
            f"[{interval['lower']:.2%}, {interval['upper']:.2%}] | "
            f"{values['unique_correct_rate']:.2%} | "
            f"{values['mean_pairwise_error_correlation']:.4f} | "
            f"{values['answer_diversity']:.4f} |"
        )
    lines.extend(["", "## Fresh C 单路", ""])
    for slot, values in metrics["c_fresh"]["slot_metrics"].items():
        lines.append(
            f"- {slot}: accuracy `{values['accuracy']:.2%}`, "
            f"active `{values['active_count']}/100`, "
            f"unique-correct `{values['unique_correct_rate']:.2%}`"
        )
    lines.extend(["", "## 配对检验", ""])
    for name, values in comparisons.items():
        lines.append(
            f"- `{name}`: left_only={values['left_only']}, "
            f"fresh_c_only={values['right_only']}, p={values['p_value']:.6f}"
        )
    lines.extend([
        "",
        "## 时间漂移",
        "",
        f"- Baseline changed: `{source_changes['Baseline']}/100`",
        f"- Raw changed: `{source_changes['Raw']}/100`",
        f"- Skill changed: `{source_changes['Skill']}/100`",
    ])
    (fresh_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def run_fresh_c(analysis: Mapping[str, Any]) -> dict[str, Any]:
    artifact_dir = Path(analysis["paths"]["artifact_dir"])
    fresh_dir = artifact_dir / "fresh_c"
    fresh_dir.mkdir(parents=True, exist_ok=True)
    core_path = ROOT / "configs/formal/task2_eviscale_core_v6_eval100.yaml"
    core = _load_yaml(core_path)
    evaluation, problems_by_id = _load_problem_sets(analysis, core)
    source_rows = _source_map(Path(analysis["paths"]["source_trace"]))
    if [row.sample_id for row in evaluation] != list(source_rows):
        raise ValueError("Eval100 order differs from the frozen source trace")
    pipeline, client = _build_pipeline(analysis, core, fresh_dir)
    candidates_path = fresh_dir / "candidates.jsonl"
    details_path = fresh_dir / "details.jsonl"
    attempts_path = fresh_dir / "attempts.jsonl"
    status_path = fresh_dir / "status.json"
    successful = _successful_map(candidates_path)
    attempts = _read_jsonl(attempts_path)
    attempt_count = {}
    for row in attempts:
        sample_id = str(row.get("sample_id") or "")
        attempt_count[sample_id] = max(
            attempt_count.get(sample_id, 0), int(row.get("attempt_index") or 0)
        )
    max_attempts = int((analysis.get("runtime") or {}).get("max_sample_attempts", 2))
    for pass_index in range(1, max_attempts + 1):
        for problem in evaluation:
            if problem.sample_id in successful:
                continue
            prior = attempt_count.get(problem.sample_id, 0)
            if prior >= max_attempts:
                continue
            try:
                compact, details = _run_sample(
                    pipeline=pipeline,
                    client=client,
                    problem=problem,
                    source_row=source_rows[problem.sample_id],
                    problems_by_id=problems_by_id,
                )
                _append_jsonl(candidates_path, compact)
                _append_jsonl(details_path, details)
                successful[problem.sample_id] = compact
                attempt = {
                    "sample_id": problem.sample_id,
                    "attempt_index": prior + 1,
                    "status": "SUCCESS",
                }
            except Exception as error:
                attempt = {
                    "sample_id": problem.sample_id,
                    "attempt_index": prior + 1,
                    "status": "FAILED",
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            _append_jsonl(attempts_path, attempt)
            attempt_count[problem.sample_id] = prior + 1
            _write_json(status_path, {
                "status": "RUNNING",
                "completed": len(successful),
                "total": len(evaluation),
                "pass_index": pass_index,
                "current_sample_id": problem.sample_id,
                "llm_calls": client.call_stats(),
            })
    failures = [
        {
            "sample_id": row.sample_id,
            "attempt_count": attempt_count.get(row.sample_id, 0),
        }
        for row in evaluation if row.sample_id not in successful
    ]
    _write_jsonl(fresh_dir / "failures.jsonl", failures)
    _write_json(fresh_dir / "call_stats.json", client.call_stats())
    status = "COMPLETE" if not failures else "COMPLETE_WITH_FAILURES"
    _write_json(status_path, {
        "status": status,
        "completed": len(successful),
        "total": len(evaluation),
        "failed": len(failures),
        "llm_calls": client.call_stats(),
    })
    if failures:
        return {"status": status, "failed": failures}
    return {"status": status, "report": build_fresh_c_report(analysis)}


def status_text(analysis: Mapping[str, Any]) -> str:
    artifact_dir = Path(analysis["paths"]["artifact_dir"])
    fresh_dir = artifact_dir / "fresh_c"
    status_path = fresh_dir / "status.json"
    status = (
        json.loads(status_path.read_text(encoding="utf-8"))
        if status_path.exists() else {"status": "NOT_STARTED"}
    )
    fresh = _successful_map(fresh_dir / "candidates.jsonl")
    lines = [
        f"Status: {status.get('status', 'NOT_STARTED')}",
        f"Progress: {len(fresh)} / 100",
    ]
    base_rows = _read_jsonl(artifact_dir / "candidate_trace.jsonl")
    partial = _method_rows(base_rows, fresh)
    if partial:
        metrics = compute_method_metrics(
            [
                {"gold": row["gold"], "answers": row["methods"]["c_fresh"]}
                for row in partial
            ],
            slots=FRESH_C_SLOTS,
        )
        lines.append(
            f"Fresh C Coverage: {metrics['candidate_coverage']:.2%} "
            f"({metrics['candidate_coverage_count']}/{len(partial)})"
        )
        lines.append(
            f"Error Corr: {metrics['mean_pairwise_error_correlation']}  "
            f"Diversity: {metrics['answer_diversity']:.4f}"
        )
        lines.append("Sources: " + "  ".join(
            f"{slot}={values['accuracy']:.2%} active={values['active_count']}"
            for slot, values in metrics["slot_metrics"].items()
        ))
    calls = status.get("llm_calls") or {}
    lines.append(
        f"Calls: logical={calls.get('logical_calls', 0)} "
        f"http_failures={calls.get('http_failures', 0)} "
        f"compact_retries={calls.get('compact_retries', 0)}"
    )
    attempts = _read_jsonl(fresh_dir / "attempts.jsonl")
    lines.append(f"Failed attempts: {sum(row.get('status') == 'FAILED' for row in attempts)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rerun fresh C candidates for Exp 2-2A")
    parser.add_argument("command", choices=("run", "report", "status"))
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    analysis = _load_yaml(args.config)
    if args.command == "run":
        print(json.dumps(run_fresh_c(analysis), ensure_ascii=False, indent=2))
    elif args.command == "report":
        print(json.dumps(build_fresh_c_report(analysis), ensure_ascii=False, indent=2))
    else:
        print(status_text(analysis))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
