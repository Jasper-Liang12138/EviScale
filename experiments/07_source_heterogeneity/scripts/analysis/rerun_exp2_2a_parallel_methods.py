from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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
from scripts.analysis.rerun_exp2_2a_abc_multiseed import (
    _core_with_seeds,
    _gold_map,
    _mean_ci,
    _no_skill_result,
    _source_result,
    _sum_call_stats,
    build_seed_runs,
)
from scripts.analysis.rerun_exp2_2a_fresh_c import (
    _build_pipeline,
    _load_problem_sets,
    _load_yaml,
    _source_map,
    _stats_delta,
    final_round_context,
    reconstruct_admission,
)


METHODS = ("direct_repeat", "prompt_diverse", "aha_sources")
METHOD_LABELS = {
    "direct_repeat": "Repeated Direct",
    "prompt_diverse": "Prompt-Diverse",
    "aha_sources": "EviScale Sources",
}


def build_method_specs(method: str, seed: int) -> dict[str, CandidateSpec]:
    if method == "direct_repeat":
        return {
            "D1": CandidateSpec(method, "D1", seed, 1000, 2400, 3000),
            "D2": CandidateSpec(method, "D2", seed, 1400, 3200, 8000),
            "D3": CandidateSpec(method, "D3", seed, 1600, 4096, 8000),
        }
    if method == "prompt_diverse":
        return {
            "P1": CandidateSpec(method, "P1", seed, 1000, 2400, 3000),
            "P2": CandidateSpec(
                method, "P2", seed, 1400, 3200, 8000,
                protocol="structural",
            ),
            "P3": CandidateSpec(
                method, "P3", seed, 1600, 4096, 8000,
                protocol="skeptical",
            ),
        }
    if method == "aha_sources":
        return {}
    raise ValueError(f"unknown method: {method}")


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


def _successful_map(path: Path) -> dict[str, dict[str, Any]]:
    return {
        str(row["sample_id"]): row
        for row in _read_jsonl_stable(path)
        if row.get("sample_id") and isinstance(row.get("answers"), Mapping)
    }


def _read_jsonl_stable(path: Path) -> list[dict[str, Any]]:
    for attempt in range(10):
        try:
            return _read_jsonl(path)
        except (json.JSONDecodeError, OSError):
            if attempt == 9:
                raise
            time.sleep(0.05)
    return []


def _read_status_stable(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"status": "NOT_STARTED"}
    for attempt in range(10):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                return payload
        except (json.JSONDecodeError, OSError):
            pass
        if attempt < 9:
            time.sleep(0.05)
    return {"status": "UPDATING"}


def _execute_direct(
    *,
    method: str,
    seed: int,
    pipeline: Any,
    client: Any,
    problem: Any,
    existing: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    query = problem.to_inference_input()
    specs = build_method_specs(method, seed)
    results = {task: dict(value) for task, value in existing.items()}
    tasks: dict[str, Callable[[], dict[str, Any]]] = {}
    for task_id, spec in specs.items():
        if task_id not in results:
            tasks[task_id] = lambda spec=spec: _call_live_candidate(
                client=client,
                adapter=pipeline.adapter,
                query=query,
                spec=spec,
            )
    before = client.call_stats()
    if tasks:
        with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
            futures = {task: executor.submit(call) for task, call in tasks.items()}
            for task in specs:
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
    return {
        "sample_id": problem.sample_id,
        "status": (
            "SUCCESS" if all(
                results.get(task, {}).get("status") == "SUCCESS" for task in specs
            ) else "FAILED"
        ),
        "task_results": results,
        "llm_calls": _stats_delta(before, client.call_stats()),
    }, results


def _execute_eviscale(
    *,
    pipeline: Any,
    client: Any,
    problem: Any,
    source_row: Mapping[str, Any],
    problems_by_id: Mapping[str, Any],
    existing: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    query = problem.to_inference_input()
    admission_payload = source_row.get("admission")
    if not isinstance(admission_payload, Mapping):
        raise ValueError("source trace is missing admission")
    admission = reconstruct_admission(admission_payload, problems_by_id)
    feedback, excluded = final_round_context(source_row)
    raw_payload = pipeline._raw_prompt_payload(admission)
    skill_payload = list(admission.admitted_skills)[:3]
    results = {task: dict(value) for task, value in existing.items()}
    if not skill_payload and "Skill" not in results:
        results["Skill"] = _no_skill_result()
    tasks: dict[str, Callable[[], dict[str, Any]]] = {}
    for source, slot in (("baseline", "Baseline"), ("raw", "Raw"), ("skill", "Skill")):
        if slot in results or (source == "skill" and not skill_payload):
            continue
        tasks[slot] = lambda source=source: _source_result(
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
            for slot in METHOD_SLOTS["aha_sources"]:
                if slot not in futures:
                    continue
                try:
                    results[slot] = futures[slot].result()
                except Exception as error:
                    results[slot] = {
                        "status": "FAILED",
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
    return {
        "sample_id": problem.sample_id,
        "status": (
            "SUCCESS" if all(
                results.get(slot, {}).get("status") == "SUCCESS"
                for slot in METHOD_SLOTS["aha_sources"]
            ) else "FAILED"
        ),
        "task_results": results,
        "llm_calls": _stats_delta(before, client.call_stats()),
    }, results


def _method_root(analysis: Mapping[str, Any], method: str) -> Path:
    return (
        Path(analysis["paths"]["artifact_dir"])
        / "fresh_abc_parallel_methods"
        / "methods"
        / method
    )


def _select_seed_runs(
    seed_runs: Sequence[Mapping[str, Any]], selected_seed: int | None
) -> list[dict[str, Any]]:
    selected = [dict(run) for run in seed_runs if (
        selected_seed is None or int(run["seed"]) == selected_seed
    )]
    if selected_seed is not None and not selected:
        raise ValueError(f"seed {selected_seed} is not in abc_multiseed.seed_pool")
    return selected


def _write_json_atomic(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    _write_json(temporary, payload)
    temporary.replace(path)


def _write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    _write_jsonl(temporary, rows)
    temporary.replace(path)


def _aggregate_method_status(
    root: Path,
    method: str,
    seed_runs: Sequence[Mapping[str, Any]],
    **context: Any,
) -> dict[str, Any]:
    completed = sum(
        len(_successful_map(root / "runs" / run["run_id"] / "candidates.jsonl"))
        for run in seed_runs
    )
    terminal = all(
        (root / "runs" / run["run_id"] / "failures.jsonl").exists()
        for run in seed_runs
    )
    failures = [
        {"run_id": run["run_id"], **failure}
        for run in seed_runs
        for failure in _read_jsonl_stable(
            root / "runs" / run["run_id"] / "failures.jsonl"
        )
    ]
    attempts = [
        row
        for run in seed_runs
        for row in _read_jsonl_stable(
            root / "runs" / run["run_id"] / "attempts.jsonl"
        )
    ]
    if completed == 500 and not failures:
        status = "COMPLETE"
    elif terminal and failures:
        status = "COMPLETE_WITH_FAILURES"
    else:
        status = "RUNNING"
    payload = {
        "status": status,
        "method": method,
        "completed_sample_runs": completed,
        "total_sample_runs": 500,
        "failed": len(failures),
        "llm_calls": _sum_call_stats(attempts),
        **context,
    }
    _write_jsonl_atomic(root / "failures.jsonl", failures)
    _write_json_atomic(root / "status.json", payload)
    return payload


def run_method(
    analysis: Mapping[str, Any],
    method: str,
    *,
    selected_seed: int | None = None,
) -> dict[str, Any]:
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    root = _method_root(analysis, method)
    root.mkdir(parents=True, exist_ok=True)
    core = _load_yaml(ROOT / "configs/formal/task2_eviscale_core_v6_eval100.yaml")
    evaluation, problems_by_id = _load_problem_sets(analysis, core)
    source_rows = _source_map(Path(analysis["paths"]["source_trace"]))
    if [row.sample_id for row in evaluation] != list(source_rows):
        raise ValueError("Eval100 order differs from frozen source trace")
    all_seed_runs = build_seed_runs(analysis)
    seed_runs = _select_seed_runs(all_seed_runs, selected_seed)
    _write_json_atomic(
        root / "seed_manifest.json", {"method": method, "runs": all_seed_runs}
    )
    max_attempts = int((analysis.get("runtime") or {}).get("max_sample_attempts", 2))
    max_inflight = int((analysis.get("abc_multiseed") or {}).get(
        "max_inflight_per_method", 3
    ))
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
                try:
                    if method == "aha_sources":
                        attempt, results = _execute_eviscale(
                            pipeline=pipeline,
                            client=client,
                            problem=problem,
                            source_row=source_rows[problem.sample_id],
                            problems_by_id=problems_by_id,
                            existing=existing,
                        )
                    else:
                        attempt, results = _execute_direct(
                            method=method,
                            seed=int(seed_run["seed"]),
                            pipeline=pipeline,
                            client=client,
                            problem=problem,
                            existing=existing,
                        )
                except Exception as error:
                    results = existing
                    attempt = {
                        "sample_id": problem.sample_id,
                        "status": "FAILED",
                        "task_results": existing,
                        "llm_calls": {},
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                attempt.update({
                    "attempt_index": len(prior_rows) + 1,
                    "run_id": seed_run["run_id"],
                    "seed": seed_run["seed"],
                })
                _append_jsonl(attempts_path, attempt)
                attempts_by_sample.setdefault(problem.sample_id, []).append(attempt)
                if attempt["status"] == "SUCCESS":
                    answers = {
                        slot: results[slot].get("answer")
                        for slot in METHOD_SLOTS[method]
                    }
                    compact = {
                        "sample_id": problem.sample_id,
                        "run_id": seed_run["run_id"],
                        "seed": seed_run["seed"],
                        "answers": answers,
                    }
                    _append_jsonl(candidates_path, compact)
                    _append_jsonl(details_path, {**compact, "task_results": results})
                    successful[problem.sample_id] = compact
                _aggregate_method_status(
                    root,
                    method,
                    all_seed_runs,
                    current_run_id=seed_run["run_id"],
                    current_sample_id=problem.sample_id,
                    pass_index=pass_index,
                    worker_seed=seed_run["seed"],
                )
        failures = [
            {
                "sample_id": problem.sample_id,
                "attempt_count": len(attempts_by_sample.get(problem.sample_id, [])),
                "missing_tasks": sorted(
                    set(METHOD_SLOTS[method])
                    - set(_successful_tasks(attempts_by_sample.get(problem.sample_id, [])))
                ),
            }
            for problem in evaluation if problem.sample_id not in successful
        ]
        _write_jsonl(run_dir / "failures.jsonl", failures)
    return _aggregate_method_status(
        root,
        method,
        all_seed_runs,
        worker_seed=selected_seed,
    )


def _ordered_candidates(
    path: Path, sample_order: Sequence[str]
) -> list[dict[str, Any]]:
    by_id = _successful_map(path)
    return [by_id[sample_id] for sample_id in sample_order if sample_id in by_id]


def status_text(analysis: Mapping[str, Any]) -> str:
    source_rows = _source_map(Path(analysis["paths"]["source_trace"]))
    gold_by_id = _gold_map(source_rows)
    sample_order = list(source_rows)
    seed_runs = build_seed_runs(analysis)
    lines = ["Experiment 2-2A: three parallel method jobs"]
    total_completed = 0
    total_calls: dict[str, float | int] = {}
    for method in METHODS:
        root = _method_root(analysis, method)
        status_path = root / "status.json"
        status = _read_status_stable(status_path)
        completed = int(status.get("completed_sample_runs") or 0)
        total_completed += completed
        lines.append(
            f"\n[{METHOD_LABELS[method]}] {status.get('status', 'NOT_STARTED')} "
            f"{completed}/500"
        )
        completed_coverages = []
        for run in seed_runs:
            candidates = _ordered_candidates(
                root / "runs" / run["run_id"] / "candidates.jsonl",
                sample_order,
            )
            if not candidates:
                lines.append(f"  seed={run['seed']}: 0/100")
                continue
            metric_rows = [
                {
                    "sample_id": row["sample_id"],
                    "gold": gold_by_id[row["sample_id"]],
                    "answers": row["answers"],
                }
                for row in candidates
            ]
            metrics = compute_method_metrics(metric_rows, slots=METHOD_SLOTS[method])
            if len(candidates) == 100:
                completed_coverages.append(metrics["candidate_coverage"])
            lines.append(
                f"  seed={run['seed']}: {len(candidates)}/100  "
                f"Coverage={metrics['candidate_coverage']:.1%}  "
                f"Corr={metrics['mean_pairwise_error_correlation']}  "
                f"Diversity={metrics['answer_diversity']:.3f}"
            )
        if completed_coverages:
            lines.append(
                f"  completed-seed mean Coverage={statistics.fmean(completed_coverages):.2%}"
            )
        calls = status.get("llm_calls") or {}
        for key, value in calls.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                total_calls[key] = total_calls.get(key, 0) + value
    lines.extend([
        "",
        f"Overall progress: {total_completed}/1500 method-sample-runs",
        (
            f"Calls: logical={total_calls.get('logical_calls', 0)} "
            f"failures={total_calls.get('http_failures', 0)} "
            f"tokens={total_calls.get('total_tokens', 0)} "
            f"cost=${float(total_calls.get('reported_cost', 0.0)):.6f}"
        ),
    ])
    return "\n".join(lines)


def build_report(analysis: Mapping[str, Any]) -> dict[str, Any]:
    source_rows = _source_map(Path(analysis["paths"]["source_trace"]))
    gold_by_id = _gold_map(source_rows)
    sample_order = list(source_rows)
    seed_runs = build_seed_runs(analysis)
    run_reports = []
    per_method_metrics: dict[str, list[dict[str, Any]]] = {
        method: [] for method in METHODS
    }
    output_root = (
        Path(analysis["paths"]["artifact_dir"])
        / "fresh_abc_parallel_methods"
    )
    for run in seed_runs:
        method_rows = {}
        metrics = {}
        for method in METHODS:
            candidates = _ordered_candidates(
                _method_root(analysis, method)
                / "runs" / run["run_id"] / "candidates.jsonl",
                sample_order,
            )
            if len(candidates) != 100:
                raise ValueError(
                    f"{method} seed={run['seed']} has {len(candidates)}/100 samples"
                )
            rows = [
                {
                    "sample_id": row["sample_id"],
                    "gold": gold_by_id[row["sample_id"]],
                    "answers": row["answers"],
                }
                for row in candidates
            ]
            method_rows[method] = rows
            metrics[method] = compute_method_metrics(rows, slots=METHOD_SLOTS[method])
            per_method_metrics[method].append(metrics[method])
        comparisons = {}
        for left_index, left in enumerate(METHODS):
            for right in METHODS[left_index + 1:]:
                left_vector = [
                    row["gold"] in {value for value in row["answers"].values() if value}
                    for row in method_rows[left]
                ]
                right_vector = [
                    row["gold"] in {value for value in row["answers"].values() if value}
                    for row in method_rows[right]
                ]
                comparisons[f"{left}__{right}"] = mcnemar_exact(left_vector, right_vector)
        run_reports.append({**run, "metrics": metrics, "coverage_mcnemar": comparisons})
    aggregate = {
        method: {
            metric: _mean_ci([
                float(values[metric]) for values in per_method_metrics[method]
            ], lower_bound=(-1.0 if metric == "mean_pairwise_error_correlation" else 0.0))
            for metric in (
                "candidate_coverage",
                "unique_correct_rate",
                "mean_pairwise_error_correlation",
                "disagreement_rate",
                "answer_diversity",
            )
        }
        for method in METHODS
    }
    report = {
        "experiment": "exp2_2a_three_parallel_methods_five_seeds",
        "seed_runs": seed_runs,
        "run_reports": run_reports,
        "aggregate": aggregate,
    }
    _write_json(output_root / "metrics.json", report)
    lines = [
        "# 实验 2-2A：三方法并行、五 Seed 重复",
        "",
        "| Method | Coverage mean | Coverage std | Error Corr. mean | Diversity mean |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        values = aggregate[method]
        lines.append(
            f"| {METHOD_LABELS[method]} | "
            f"{values['candidate_coverage']['mean']:.2%} | "
            f"{values['candidate_coverage']['std']:.2%} | "
            f"{values['mean_pairwise_error_correlation']['mean']:.4f} | "
            f"{values['answer_diversity']['mean']:.4f} |"
        )
    (output_root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parallel five-seed Experiment 2-2A")
    parser.add_argument("command", choices=("run-method", "status", "report"))
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    analysis = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(analysis, dict):
        raise ValueError("analysis config must be an object")
    if args.command == "run-method":
        if args.method is None:
            parser.error("run-method requires --method")
        print(json.dumps(
            run_method(analysis, args.method, selected_seed=args.seed),
            ensure_ascii=False,
            indent=2,
        ))
    elif args.command == "report":
        print(json.dumps(build_report(analysis), ensure_ascii=False, indent=2))
    else:
        print(status_text(analysis))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
