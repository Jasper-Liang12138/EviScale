from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence


class ProblemLike(Protocol):
    sample_id: str


class PipelineLike(Protocol):
    def run_problem(self, problem: ProblemLike) -> Any: ...


class AttemptWriter(Protocol):
    def write_attempt(self, payload: Mapping[str, Any]) -> None: ...


@dataclass(frozen=True)
class EvaluationExecution:
    attempted_sample_ids: tuple[str, ...]
    successful_sample_ids: tuple[str, ...]
    failures: tuple[dict[str, Any], ...]
    attempt_count: int
    retry_attempt_count: int


def execute_two_pass(
    problems: Sequence[ProblemLike],
    *,
    pipeline: PipelineLike,
    writer: AttemptWriter,
    existing_success_ids: set[str] | None = None,
    existing_attempt_counts: Mapping[str, int] | None = None,
    failure_policy: str = "skip",
    max_attempts: int = 2,
) -> EvaluationExecution:
    if failure_policy not in {"skip", "fail"}:
        raise ValueError("failure_policy must be skip or fail")
    if max_attempts != 2:
        raise ValueError("EviScale Core v6.0 requires exactly two sample attempts")

    successful = set(existing_success_ids or ())
    attempt_counts = dict(existing_attempt_counts or {})
    attempted: list[str] = []
    success_order: list[str] = []
    latest_failures: dict[str, dict[str, Any]] = {}
    current = [problem for problem in problems if problem.sample_id not in successful]
    attempt_total = 0
    retry_total = 0

    for pass_index in range(1, max_attempts + 1):
        if not current:
            break
        failed_problems = []
        for problem in current:
            sample_id = problem.sample_id
            attempt_index = attempt_counts.get(sample_id, 0) + 1
            attempt_counts[sample_id] = attempt_index
            attempt_total += 1
            retry_total += int(pass_index > 1)
            attempted.append(sample_id)
            started = time.perf_counter()
            try:
                pipeline.run_problem(problem)
            except Exception as error:
                attempt = {
                    "sample_id": sample_id,
                    "attempt_index": attempt_index,
                    "pass_index": pass_index,
                    "stage": "sample_pipeline",
                    "outcome": "FAILED",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "elapsed_seconds": time.perf_counter() - started,
                }
                writer.write_attempt(attempt)
                latest_failures[sample_id] = attempt
                if failure_policy == "fail":
                    raise
                failed_problems.append(problem)
            else:
                writer.write_attempt({
                    "sample_id": sample_id,
                    "attempt_index": attempt_index,
                    "pass_index": pass_index,
                    "stage": "sample_pipeline",
                    "outcome": "SUCCESS",
                    "elapsed_seconds": time.perf_counter() - started,
                })
                successful.add(sample_id)
                success_order.append(sample_id)
                latest_failures.pop(sample_id, None)
        current = failed_problems

    return EvaluationExecution(
        attempted_sample_ids=tuple(attempted),
        successful_sample_ids=tuple(success_order),
        failures=tuple(
            latest_failures[sample_id] for sample_id in sorted(latest_failures)
        ),
        attempt_count=attempt_total,
        retry_attempt_count=retry_total,
    )
