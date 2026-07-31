from dataclasses import dataclass

import pytest

from eviscale.evaluation_runner import execute_two_pass


@dataclass
class Problem:
    sample_id: str


class Writer:
    def __init__(self):
        self.attempts = []

    def write_attempt(self, payload):
        self.attempts.append(dict(payload))


class Pipeline:
    def __init__(self, failures_before_success):
        self.failures_before_success = dict(failures_before_success)
        self.calls = {}

    def run_problem(self, problem):
        count = self.calls.get(problem.sample_id, 0) + 1
        self.calls[problem.sample_id] = count
        if count <= self.failures_before_success.get(problem.sample_id, 0):
            raise RuntimeError(f"failure-{count}")
        return problem.sample_id


def test_two_pass_retries_only_first_pass_failures():
    writer = Writer()
    pipeline = Pipeline({"a": 1, "b": 0})

    result = execute_two_pass(
        [Problem("a"), Problem("b")],
        pipeline=pipeline,
        writer=writer,
    )

    assert pipeline.calls == {"a": 2, "b": 1}
    assert result.successful_sample_ids == ("b", "a")
    assert result.failures == ()
    assert result.attempt_count == 3
    assert result.retry_attempt_count == 1
    assert [row["outcome"] for row in writer.attempts] == [
        "FAILED", "SUCCESS", "SUCCESS"
    ]


def test_two_pass_returns_final_failure_after_second_attempt():
    writer = Writer()
    pipeline = Pipeline({"a": 2})

    result = execute_two_pass(
        [Problem("a")],
        pipeline=pipeline,
        writer=writer,
    )

    assert len(result.failures) == 1
    assert result.failures[0]["attempt_index"] == 2
    assert result.failures[0]["error_type"] == "RuntimeError"


def test_fail_policy_raises_without_second_pass():
    writer = Writer()
    pipeline = Pipeline({"a": 2})

    with pytest.raises(RuntimeError, match="failure-1"):
        execute_two_pass(
            [Problem("a")],
            pipeline=pipeline,
            writer=writer,
            failure_policy="fail",
        )

    assert pipeline.calls == {"a": 1}


def test_existing_success_is_not_reexecuted():
    writer = Writer()
    pipeline = Pipeline({})

    result = execute_two_pass(
        [Problem("a"), Problem("b")],
        pipeline=pipeline,
        writer=writer,
        existing_success_ids={"a"},
    )

    assert pipeline.calls == {"b": 1}
    assert result.attempted_sample_ids == ("b",)
