from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eviscale_repro.aggregate import aggregate_job
from eviscale_repro.common.config import JobSpec
from eviscale_repro.common.data import Sample
from eviscale_repro.methods.base import MethodResult
from eviscale_repro.runner import run_job


class FixedMethod:
    method_id = "fixed"

    def __init__(self, predictions: dict[str, str]) -> None:
        self.predictions = predictions
        self.calls: list[str] = []

    def run(self, sample: Sample, _client: Any, *, seed: int) -> MethodResult:
        self.calls.append(sample.sample_id)
        prediction = self.predictions[sample.sample_id]
        return MethodResult(
            prediction=prediction,
            parse_ok=True,
            calls=(
                {
                    "stage": "fixed",
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 2,
                        "total_tokens": 12,
                        "cost": 0.001,
                    },
                },
            ),
            details={"seed": seed},
        )


def _samples(tmp_path: Path) -> tuple[Sample, ...]:
    image = tmp_path / "image.svg"
    image.write_text("<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8")
    return (
        Sample(
            sample_id="s1",
            question="Q1",
            options=("A", "B", "C", "D"),
            answer="A",
            image_path=image,
            split="synthetic",
        ),
        Sample(
            sample_id="s2",
            question="Q2",
            options=("A", "B", "C", "D", "E"),
            answer="B",
            image_path=image,
            split="synthetic",
        ),
    )


def _job() -> JobSpec:
    return JobSpec(
        method_id="fixed",
        model_key="test_model",
        model_id="test/model",
        seed=213,
        job_id="fixed--test-model--seed213",
        eval_limit=100,
    )


def test_mocked_job_writes_portable_output_contract(tmp_path: Path) -> None:
    method = FixedMethod({"s1": "A", "s2": "C"})

    report = run_job(
        job=_job(),
        samples=_samples(tmp_path),
        output_root=tmp_path / "outputs",
        dataset_digest="dataset-digest",
        config_digest="config-digest",
        client=object(),
        method=method,
        resume=False,
    )

    job_dir = Path(report["job_dir"])
    assert method.calls == ["s1", "s2"]
    assert report["metrics"] == {
        "processed": 2,
        "valid": 2,
        "skipped": 0,
        "parse_failure": 0,
        "correct": 1,
        "accuracy": 0.5,
    }
    assert {
        "run_manifest.json",
        "predictions.jsonl",
        "trace.jsonl",
        "usage.json",
        "metrics.json",
    }.issubset(path.name for path in job_dir.iterdir())
    manifest = json.loads((job_dir / "run_manifest.json").read_text())
    assert manifest["state"] == "COMPLETE"
    assert manifest["dataset_digest"] == "dataset-digest"
    usage = json.loads((job_dir / "usage.json").read_text())
    assert usage["total_tokens"] == 24
    assert usage["cost"] == pytest.approx(0.002)


def test_resume_skips_structurally_valid_terminal_records(tmp_path: Path) -> None:
    samples = _samples(tmp_path)
    output_root = tmp_path / "outputs"
    first = FixedMethod({"s1": "A", "s2": "B"})
    run_job(
        job=_job(),
        samples=samples,
        output_root=output_root,
        dataset_digest="dataset",
        config_digest="config",
        client=object(),
        method=first,
        resume=False,
    )
    second = FixedMethod({"s1": "D", "s2": "D"})

    run_job(
        job=_job(),
        samples=samples,
        output_root=output_root,
        dataset_digest="dataset",
        config_digest="config",
        client=object(),
        method=second,
        resume=True,
    )

    assert second.calls == []
    rows = [
        json.loads(line)
        for line in (
            output_root
            / "fixed"
            / "test_model"
            / "seed213"
            / "predictions.jsonl"
        ).read_text().splitlines()
    ]
    assert len(rows) == 2


def _write_complete_job(job_dir: Path, count: int) -> None:
    job_dir.mkdir(parents=True)
    rows = [
        {
            "sample_id": f"sample-{index:03d}",
            "state": "valid",
            "prediction": "A" if index % 2 == 0 else "B",
            "gold": "A",
            "correct": index % 2 == 0,
            "method_id": "fixed",
            "model_id": "test/model",
            "seed": 213,
            "raw_response": None,
            "metadata": {},
        }
        for index in range(count)
    ]
    (job_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    (job_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "state": "COMPLETE",
                "method_id": "fixed",
                "model_id": "test/model",
                "seed": 213,
                "expected_samples": 100,
                "dataset_digest": "dataset",
                "config_digest": "config",
            }
        ),
        encoding="utf-8",
    )


def test_aggregation_rejects_incomplete_job(tmp_path: Path) -> None:
    job_dir = tmp_path / "incomplete"
    _write_complete_job(job_dir, 99)

    with pytest.raises(ValueError, match="expected 100"):
        aggregate_job(job_dir)


def test_aggregation_accepts_100_unique_terminal_records(tmp_path: Path) -> None:
    job_dir = tmp_path / "complete"
    _write_complete_job(job_dir, 100)

    summary = aggregate_job(job_dir)

    assert summary["processed"] == 100
    assert summary["valid"] == 100
    assert summary["correct"] == 50
    assert summary["accuracy"] == 0.5
