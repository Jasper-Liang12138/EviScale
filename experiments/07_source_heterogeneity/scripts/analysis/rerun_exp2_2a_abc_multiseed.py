from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import yaml


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analysis.exp2_2a_source_heterogeneity import (
    CandidateSpec,
    METHOD_SLOTS,
    _append_jsonl,
    _call_live_candidate,
    _coverage_vector,
    _read_jsonl,
    _write_json,
    _write_jsonl,
    compute_method_metrics,
    mcnemar_exact,
)
from scripts.analysis.rerun_exp2_2a_fresh_c import (
    _answer,
    _build_pipeline,
    _load_problem_sets,
    _load_yaml,
    _source_map,
    _stats_delta,
    final_round_context,
    reconstruct_admission,
)


SOURCE_KEYS = ("baseline", "raw", "skill")
TASK_ORDER = (
    "D1_P1",
    "D2",
    "D3",
    "P2",
    "P3",
    "C_Baseline",
    "C_Raw",
    "C_Skill",
)
SCALAR_METRICS = (
    "candidate_coverage",
    "unique_correct_rate",
    "mean_pairwise_error_correlation",
    "disagreement_rate",
    "average_unique_answer_count",
    "answer_diversity",
)


def build_seed_runs(analysis: Mapping[str, Any]) -> list[dict[str, Any]]:
    settings = analysis.get("abc_multiseed") or {}
    seed_pool = tuple(int(value) for value in settings.get(
        "seed_pool", [13, 37, 71, 101, 131]
    ))
    if len(seed_pool) != 5 or len(set(seed_pool)) != 5:
        raise ValueError("Experiment 2-2A requires exactly five distinct seeds")
    runs = []
    for index, seed in enumerate(seed_pool):
        runs.append({
            "run_index": index + 1,
            "run_id": f"r{index + 1}_seed{seed}",
            "seed": seed,
            "slot_seeds": [seed, seed, seed],
            "source_seeds": {source: seed for source in SOURCE_KEYS},
        })
    return runs


def build_direct_specs(seed_run: Mapping[str, Any]) -> dict[str, CandidateSpec]:
    seed = int(seed_run["seed"])
    return {
        "D1_P1": CandidateSpec(
            "shared_direct", "D1_P1", seed, 1000, 2400, 3000,
        ),
        "D2": CandidateSpec(
            "direct_repeat", "D2", seed, 1400, 3200, 8000,
        ),
        "D3": CandidateSpec(
            "direct_repeat", "D3", seed, 1600, 4096, 8000,
        ),
        "P2": CandidateSpec(
            "prompt_diverse", "P2", seed, 1400, 3200, 8000,
            protocol="structural",
        ),
        "P3": CandidateSpec(
            "prompt_diverse", "P3", seed, 1600, 4096, 8000,
            protocol="skeptical",
        ),
    }


def _core_with_seeds(
    core: Mapping[str, Any],
    seeds: Mapping[str, int],
    *,
    max_inflight: int,
) -> dict[str, Any]:
    payload = copy.deepcopy(dict(core))
    sampling = payload.setdefault("sampling", {})
    for source in SOURCE_KEYS:
        role = f"{source}_shg"
        row = dict(sampling.get(role) or {})
        row["seed"] = int(seeds[source])
        sampling[role] = row
    concurrency = payload.setdefault("concurrency", {})
    concurrency["max_inflight_vlm_calls"] = int(max_inflight)
    return payload


def _source_result(card: Any) -> dict[str, Any]:
    return {
        "status": "SUCCESS",
        "answer": _answer(card),
        "abstain": bool(card.abstain or card.locked_answer is None),
        "hypothesis": asdict(card),
    }


def _no_skill_result() -> dict[str, Any]:
    return {
        "status": "SUCCESS",
        "answer": None,
        "abstain": True,
        "hypothesis": None,
        "diagnostics": ["no_admitted_skills"],
    }


def _successful_tasks(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for row in rows:
        results = row.get("task_results")
        if not isinstance(results, Mapping):
            continue
        for task_id, result in results.items():
            if isinstance(result, Mapping) and result.get("status") == "SUCCESS":
                output[str(task_id)] = dict(result)
    return output


def _attempts_by_sample(path: Path) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = {}
    for row in _read_jsonl(path):
        output.setdefault(str(row.get("sample_id") or ""), []).append(row)
    return output


def _build_methods(results: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    answer = lambda task: results[task].get("answer")
    return {
        "direct_repeat": {
            "D1": answer("D1_P1"),
            "D2": answer("D2"),
            "D3": answer("D3"),
        },
        "prompt_diverse": {
            "P1": answer("D1_P1"),
            "P2": answer("P2"),
            "P3": answer("P3"),
        },
        "aha_sources": {
            "Baseline": answer("C_Baseline"),
            "Raw": answer("C_Raw"),
            "Skill": answer("C_Skill"),
        },
    }


def _execute_sample(
    *,
    pipeline: Any,
    client: Any,
    problem: Any,
    source_row: Mapping[str, Any],
    problems_by_id: Mapping[str, Any],
    seed_run: Mapping[str, Any],
    existing: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    query = problem.to_inference_input()
    admission_payload = source_row.get("admission")
    if not isinstance(admission_payload, Mapping):
        raise ValueError("source trace is missing admission")
    admission = reconstruct_admission(admission_payload, problems_by_id)
    feedback, excluded = final_round_context(source_row)
    raw_payload = pipeline._raw_prompt_payload(admission)
    skill_payload = list(admission.admitted_skills)[:3]
    direct_specs = build_direct_specs(seed_run)
    results = {task: dict(value) for task, value in existing.items()}
    if not skill_payload and "C_Skill" not in results:
        results["C_Skill"] = _no_skill_result()

    tasks: dict[str, Callable[[], dict[str, Any]]] = {}
    for task_id, spec in direct_specs.items():
        if task_id not in results:
            tasks[task_id] = lambda spec=spec: _call_live_candidate(
                client=client,
                adapter=pipeline.adapter,
                query=query,
                spec=spec,
            )
    source_task_ids = {
        "baseline": "C_Baseline",
        "raw": "C_Raw",
        "skill": "C_Skill",
    }
    for source, task_id in source_task_ids.items():
        if task_id in results or (source == "skill" and not skill_payload):
            continue
        tasks[task_id] = lambda source=source: _source_result(
            pipeline._source_grounded_for_source(
                source,
                query,
                admission,
                raw_payload=raw_payload,
                skill_payload=skill_payload,
                audit_feedback=feedback,
                excluded_answer_ids=excluded,
            )
        )

    before = client.call_stats()
    if tasks:
        with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
            futures = {task: executor.submit(call) for task, call in tasks.items()}
            for task in TASK_ORDER:
                if task not in futures:
                    continue
                try:
                    results[task] = futures[task].result()
                except Exception as error:
                    results[task] = {
                        "status": "FAILED",
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
    after = client.call_stats()
    complete = all(
        isinstance(results.get(task), Mapping)
        and results[task].get("status") == "SUCCESS"
        for task in TASK_ORDER
    )
    attempt = {
        "sample_id": problem.sample_id,
        "status": "SUCCESS" if complete else "FAILED",
        "task_results": results,
        "llm_calls": _stats_delta(before, after),
    }
    if not complete:
        return attempt, None, None
    methods = _build_methods(results)
    compact = {
        "sample_id": problem.sample_id,
        "run_id": seed_run["run_id"],
        "slot_seeds": seed_run["slot_seeds"],
        "methods": methods,
    }
    details = {
        **compact,
        "task_results": results,
        "excluded_answers": sorted(excluded),
        "audit_feedback_applied": bool(feedback),
        "shared_request": {"D1": "D1_P1", "P1": "D1_P1"},
    }
    return attempt, compact, details


def _sum_call_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | int]:
    totals: dict[str, float | int] = {}
    for row in rows:
        for key, value in (row.get("llm_calls") or {}).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            totals[key] = totals.get(key, 0) + value
    return totals


def _successful_map(path: Path) -> dict[str, dict[str, Any]]:
    return {
        str(row["sample_id"]): row
        for row in _read_jsonl(path)
        if row.get("sample_id") and isinstance(row.get("methods"), Mapping)
    }


def _metric_rows(
    candidates: Sequence[Mapping[str, Any]],
    gold_by_id: Mapping[str, str],
    method: str,
) -> list[dict[str, Any]]:
    return [
        {
            "sample_id": row["sample_id"],
            "gold": gold_by_id[str(row["sample_id"])],
            "answers": dict(row["methods"][method]),
        }
        for row in candidates
    ]


def _mean_ci(
    values: Sequence[float],
    *,
    lower_bound: float = 0.0,
    upper_bound: float = 1.0,
) -> dict[str, float]:
    mean = statistics.fmean(values)
    standard_deviation = statistics.stdev(values) if len(values) > 1 else 0.0
    half_width = 2.776 * standard_deviation / math.sqrt(len(values))
    return {
        "mean": mean,
        "std": standard_deviation,
        "min": min(values),
        "max": max(values),
        "seed_run_95ci_lower": max(lower_bound, mean - half_width),
        "seed_run_95ci_upper": min(upper_bound, mean + half_width),
    }


def _gold_map(source_rows: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    output = {}
    for sample_id, row in source_rows.items():
        answer = row.get("gold_answer") or {}
        gold = str(answer.get("answer_id") or answer.get("option_id") or "").upper()
        if not gold:
            raise ValueError(f"missing gold answer for reporter: {sample_id}")
        output[sample_id] = gold
    return output


def _coverage_stability(
    per_run_rows: Sequence[Sequence[Mapping[str, Any]]], method: str
) -> dict[str, Any]:
    frequencies: dict[str, int] = {}
    for rows in per_run_rows:
        coverage = _coverage_vector(rows, method)
        for row, covered in zip(rows, coverage):
            sample_id = str(row["sample_id"])
            frequencies[sample_id] = frequencies.get(sample_id, 0) + int(covered)
    values = list(frequencies.values())
    return {
        "covered_in_all_5": sum(value == 5 for value in values),
        "covered_in_0": sum(value == 0 for value in values),
        "seed_sensitive_1_to_4": sum(0 < value < 5 for value in values),
        "coverage_frequency_histogram": {
            str(value): values.count(value) for value in range(6)
        },
    }


def build_report(analysis: Mapping[str, Any]) -> dict[str, Any]:
    artifact_dir = Path(analysis["paths"]["artifact_dir"])
    root = artifact_dir / "fresh_abc_multiseed"
    source_rows = _source_map(Path(analysis["paths"]["source_trace"]))
    gold_by_id = _gold_map(source_rows)
    seed_runs = build_seed_runs(analysis)
    run_reports = []
    all_candidate_rows = []
    per_run_metric_rows: list[list[dict[str, Any]]] = []
    for seed_run in seed_runs:
        run_dir = root / "runs" / seed_run["run_id"]
        candidates = list(_successful_map(run_dir / "candidates.jsonl").values())
        if len(candidates) != 100:
            raise ValueError(
                f"{seed_run['run_id']} requires 100 samples; found {len(candidates)}"
            )
        ordered = [
            next(row for row in candidates if row["sample_id"] == sample_id)
            for sample_id in source_rows
        ]
        method_rows = {
            method: _metric_rows(ordered, gold_by_id, method)
            for method in METHOD_SLOTS
        }
        metrics = {
            method: compute_method_metrics(rows, slots=METHOD_SLOTS[method])
            for method, rows in method_rows.items()
        }
        combined = [
            {
                "sample_id": row["sample_id"],
                "gold": gold_by_id[str(row["sample_id"])],
                "methods": row["methods"],
            }
            for row in ordered
        ]
        comparisons = {}
        methods = tuple(METHOD_SLOTS)
        for left_index, left in enumerate(methods):
            for right in methods[left_index + 1:]:
                comparisons[f"{left}__{right}"] = mcnemar_exact(
                    _coverage_vector(combined, left),
                    _coverage_vector(combined, right),
                )
        run_reports.append({
            **seed_run,
            "metrics": metrics,
            "coverage_mcnemar": comparisons,
            "llm_calls": _sum_call_stats(_read_jsonl(run_dir / "attempts.jsonl")),
        })
        per_run_metric_rows.append(combined)
        all_candidate_rows.extend({"run_id": seed_run["run_id"], **row} for row in combined)

    aggregate = {}
    for method in METHOD_SLOTS:
        aggregate[method] = {
            metric: _mean_ci(
                [float(run["metrics"][method][metric]) for run in run_reports],
                lower_bound=(-1.0 if metric == "mean_pairwise_error_correlation" else 0.0),
            )
            for metric in SCALAR_METRICS
        }
        aggregate[method]["slot_accuracy"] = {
            slot: _mean_ci([
                float(run["metrics"][method]["slot_metrics"][slot]["accuracy"])
                for run in run_reports
            ])
            for slot in METHOD_SLOTS[method]
        }
        aggregate[method]["coverage_stability"] = _coverage_stability(
            per_run_metric_rows, method
        )
    report = {
        "experiment": "exp2_2a_abc_multiseed",
        "design": {
            "seed_pool": [13, 37, 71, 101, 131],
            "seed_runs": seed_runs,
            "methods_per_seed_run": list(METHOD_SLOTS),
            "same_seed_within_each_method": True,
            "same_seed_across_aha_sources": True,
            "shared_logical_request": "A.D1 == B.P1",
            "candidate_union_across_seed_runs_reported": False,
            "c_ea": "frozen from 704cc11 trace",
            "c_ccea": "not run",
        },
        "run_reports": run_reports,
        "aggregate": aggregate,
        "llm_calls": _sum_call_stats([
            {"llm_calls": run["llm_calls"]} for run in run_reports
        ]),
    }
    _write_jsonl(root / "candidate_trace.jsonl", all_candidate_rows)
    _write_json(root / "metrics.json", report)
    labels = {
        "direct_repeat": "A: Repeated Direct",
        "prompt_diverse": "B: Prompt-Diverse Direct",
        "aha_sources": "C: EviScale Sources",
    }
    lines = [
        "# 实验 2-2A：A/B/C 五 Seed 重复实验",
        "",
        "每轮用同一组 seed 同时运行 A、B、C；C 固定复用原 EA admission。",
        "主结果为五轮均值，不把五轮候选合并成更大的 Candidate Set。",
        "",
        "| Run | Seed | A Coverage | B Coverage | C Coverage | A Corr. | B Corr. | C Corr. |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for run in run_reports:
        metrics = run["metrics"]
        lines.append(
            f"| {run['run_id']} | {run['seed']} | "
            f"{metrics['direct_repeat']['candidate_coverage']:.2%} | "
            f"{metrics['prompt_diverse']['candidate_coverage']:.2%} | "
            f"{metrics['aha_sources']['candidate_coverage']:.2%} | "
            f"{metrics['direct_repeat']['mean_pairwise_error_correlation']:.4f} | "
            f"{metrics['prompt_diverse']['mean_pairwise_error_correlation']:.4f} | "
            f"{metrics['aha_sources']['mean_pairwise_error_correlation']:.4f} |"
        )
    lines.extend(["", "## 五轮聚合", ""])
    for method, label in labels.items():
        coverage = aggregate[method]["candidate_coverage"]
        correlation = aggregate[method]["mean_pairwise_error_correlation"]
        diversity = aggregate[method]["answer_diversity"]
        stability = aggregate[method]["coverage_stability"]
        lines.append(
            f"- {label}: Coverage `{coverage['mean']:.2%} +/- {coverage['std']:.2%}`, "
            f"Error Corr. `{correlation['mean']:.4f} +/- {correlation['std']:.4f}`, "
            f"Diversity `{diversity['mean']:.4f} +/- {diversity['std']:.4f}`; "
            f"seed-sensitive `{stability['seed_sensitive_1_to_4']}/100`"
        )
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def _all_attempt_rows(root: Path, seed_runs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for seed_run in seed_runs:
        rows.extend(_read_jsonl(root / "runs" / seed_run["run_id"] / "attempts.jsonl"))
    return rows


def _write_root_status(
    root: Path,
    seed_runs: Sequence[Mapping[str, Any]],
    **extra: Any,
) -> None:
    completed = sum(
        len(_successful_map(root / "runs" / run["run_id"] / "candidates.jsonl"))
        for run in seed_runs
    )
    _write_json(root / "status.json", {
        "status": "RUNNING",
        "completed_sample_runs": completed,
        "total_sample_runs": 500,
        "llm_calls": _sum_call_stats(_all_attempt_rows(root, seed_runs)),
        **extra,
    })


def run_multiseed(analysis: Mapping[str, Any]) -> dict[str, Any]:
    artifact_dir = Path(analysis["paths"]["artifact_dir"])
    root = artifact_dir / "fresh_abc_multiseed"
    root.mkdir(parents=True, exist_ok=True)
    core = _load_yaml(ROOT / "configs/formal/task2_eviscale_core_v6_eval100.yaml")
    evaluation, problems_by_id = _load_problem_sets(analysis, core)
    source_rows = _source_map(Path(analysis["paths"]["source_trace"]))
    if [row.sample_id for row in evaluation] != list(source_rows):
        raise ValueError("Eval100 order differs from frozen source trace")
    seed_runs = build_seed_runs(analysis)
    _write_json(root / "seed_manifest.json", {"runs": seed_runs})
    max_attempts = int((analysis.get("runtime") or {}).get("max_sample_attempts", 2))
    max_inflight = int((analysis.get("abc_multiseed") or {}).get("max_inflight", 8))
    for seed_run in seed_runs:
        run_dir = root / "runs" / seed_run["run_id"]
        run_dir.mkdir(parents=True, exist_ok=True)
        pipeline, client = _build_pipeline(
            analysis,
            _core_with_seeds(
                core,
                seed_run["source_seeds"],
                max_inflight=max_inflight,
            ),
            run_dir,
        )
        candidates_path = run_dir / "candidates.jsonl"
        details_path = run_dir / "details.jsonl"
        attempts_path = run_dir / "attempts.jsonl"
        successful = _successful_map(candidates_path)
        attempts_by_sample = _attempts_by_sample(attempts_path)
        for pass_index in range(1, max_attempts + 1):
            for problem in evaluation:
                if problem.sample_id in successful:
                    continue
                prior_rows = attempts_by_sample.get(problem.sample_id, [])
                if len(prior_rows) >= max_attempts:
                    continue
                existing = _successful_tasks(prior_rows)
                attempt, compact, details = _execute_sample(
                    pipeline=pipeline,
                    client=client,
                    problem=problem,
                    source_row=source_rows[problem.sample_id],
                    problems_by_id=problems_by_id,
                    seed_run=seed_run,
                    existing=existing,
                )
                attempt["attempt_index"] = len(prior_rows) + 1
                attempt["run_id"] = seed_run["run_id"]
                _append_jsonl(attempts_path, attempt)
                attempts_by_sample.setdefault(problem.sample_id, []).append(attempt)
                if compact is not None and details is not None:
                    _append_jsonl(candidates_path, compact)
                    _append_jsonl(details_path, details)
                    successful[problem.sample_id] = compact
                _write_root_status(
                    root,
                    seed_runs,
                    current_run_id=seed_run["run_id"],
                    current_sample_id=problem.sample_id,
                    pass_index=pass_index,
                )
        failures = [
            {
                "sample_id": problem.sample_id,
                "attempt_count": len(attempts_by_sample.get(problem.sample_id, [])),
                "missing_tasks": sorted(set(TASK_ORDER) - set(_successful_tasks(
                    attempts_by_sample.get(problem.sample_id, [])
                ))),
            }
            for problem in evaluation if problem.sample_id not in successful
        ]
        _write_jsonl(run_dir / "failures.jsonl", failures)
        _write_json(run_dir / "status.json", {
            "status": "COMPLETE" if not failures else "COMPLETE_WITH_FAILURES",
            "completed": len(successful),
            "total": 100,
            "failed": len(failures),
            "slot_seeds": seed_run["slot_seeds"],
            "llm_calls": _sum_call_stats(_read_jsonl(attempts_path)),
        })
    failures = []
    for seed_run in seed_runs:
        failures.extend({
            "run_id": seed_run["run_id"], **row
        } for row in _read_jsonl(
            root / "runs" / seed_run["run_id"] / "failures.jsonl"
        ))
    status = "COMPLETE" if not failures else "COMPLETE_WITH_FAILURES"
    final_status = {
        "status": status,
        "completed_sample_runs": sum(
            len(_successful_map(root / "runs" / run["run_id"] / "candidates.jsonl"))
            for run in seed_runs
        ),
        "total_sample_runs": 500,
        "failed": len(failures),
        "llm_calls": _sum_call_stats(_all_attempt_rows(root, seed_runs)),
    }
    _write_jsonl(root / "failures.jsonl", failures)
    _write_json(root / "status.json", final_status)
    if failures:
        return final_status
    return {**final_status, "report": build_report(analysis)}


def status_text(analysis: Mapping[str, Any]) -> str:
    artifact_dir = Path(analysis["paths"]["artifact_dir"])
    root = artifact_dir / "fresh_abc_multiseed"
    status_path = root / "status.json"
    status = (
        json.loads(status_path.read_text(encoding="utf-8"))
        if status_path.exists() else {"status": "NOT_STARTED"}
    )
    source_rows = _source_map(Path(analysis["paths"]["source_trace"]))
    gold_by_id = _gold_map(source_rows)
    lines = [
        f"Status: {status.get('status', 'NOT_STARTED')}",
        f"Progress: {status.get('completed_sample_runs', 0)} / 500 sample-runs",
    ]
    completed_by_method: dict[str, list[float]] = {method: [] for method in METHOD_SLOTS}
    for seed_run in build_seed_runs(analysis):
        run_dir = root / "runs" / seed_run["run_id"]
        candidates = list(_successful_map(run_dir / "candidates.jsonl").values())
        if not candidates:
            lines.append(f"{seed_run['run_id']}: 0/100")
            continue
        metrics = {}
        for method in METHOD_SLOTS:
            rows = _metric_rows(candidates, gold_by_id, method)
            metrics[method] = compute_method_metrics(rows, slots=METHOD_SLOTS[method])
            if len(candidates) == 100:
                completed_by_method[method].append(metrics[method]["candidate_coverage"])
        lines.append(
            f"{seed_run['run_id']}: {len(candidates)}/100  "
            f"A={metrics['direct_repeat']['candidate_coverage']:.1%}  "
            f"B={metrics['prompt_diverse']['candidate_coverage']:.1%}  "
            f"C={metrics['aha_sources']['candidate_coverage']:.1%}  "
            f"Corr(A/B/C)="
            f"{metrics['direct_repeat']['mean_pairwise_error_correlation']}/"
            f"{metrics['prompt_diverse']['mean_pairwise_error_correlation']}/"
            f"{metrics['aha_sources']['mean_pairwise_error_correlation']}"
        )
    if any(completed_by_method.values()):
        lines.append("Completed-run Coverage means: " + "  ".join(
            f"{method}={statistics.fmean(values):.2%}"
            for method, values in completed_by_method.items() if values
        ))
    calls = status.get("llm_calls") or {}
    lines.append(
        f"Calls: logical={calls.get('logical_calls', 0)} "
        f"http_failures={calls.get('http_failures', 0)} "
        f"compact_retries={calls.get('compact_retries', 0)} "
        f"tokens={calls.get('total_tokens', 0)} "
        f"cost=${float(calls.get('reported_cost', 0.0)):.6f}"
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Five-seed A/B/C Experiment 2-2A")
    parser.add_argument("command", choices=("run", "report", "status"))
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    analysis = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(analysis, dict):
        raise ValueError("analysis config must be an object")
    if args.command == "run":
        print(json.dumps(run_multiseed(analysis), ensure_ascii=False, indent=2))
    elif args.command == "report":
        print(json.dumps(build_report(analysis), ensure_ascii=False, indent=2))
    else:
        print(status_text(analysis))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
