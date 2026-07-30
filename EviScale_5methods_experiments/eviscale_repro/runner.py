from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .common.config import JobSpec
from .common.data import Sample
from .common.records import TERMINAL_STATES, TerminalRecord
from .common.usage import Usage, sum_usage
from .methods.base import MethodAdapter


def sha256_files(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(path.resolve() for path in paths):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            value["_line_number"] = line_number
            rows.append(value)
    return rows


def _terminal_by_sample(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(path):
        sample_id = str(row.get("sample_id") or "")
        structurally_terminal = (
            sample_id
            and row.get("state") in TERMINAL_STATES
            and "method_id" in row
            and "model_id" in row
            and "seed" in row
            and "gold" in row
            and "correct" in row
        )
        if not structurally_terminal:
            continue
        if sample_id in rows:
            raise ValueError(f"duplicate terminal sample ID: {sample_id}")
        rows[sample_id] = row
    return rows


def _metrics(rows: Iterable[dict[str, Any]]) -> dict[str, int | float]:
    records = tuple(rows)
    processed = len(records)
    valid = sum(row.get("state") == "valid" for row in records)
    skipped = sum(row.get("state") == "skipped" for row in records)
    parse_failure = sum(row.get("state") == "parse_failure" for row in records)
    correct = sum(bool(row.get("correct")) for row in records)
    return {
        "processed": processed,
        "valid": valid,
        "skipped": skipped,
        "parse_failure": parse_failure,
        "correct": correct,
        "accuracy": correct / valid if valid else 0.0,
    }


def run_job(
    *,
    job: JobSpec,
    samples: tuple[Sample, ...],
    output_root: Path,
    dataset_digest: str,
    config_digest: str,
    client: Any,
    method: MethodAdapter,
    resume: bool,
) -> dict[str, Any]:
    if len({sample.sample_id for sample in samples}) != len(samples):
        raise ValueError("samples must have unique IDs")
    job_dir = output_root / job.method_id / job.model_key / f"seed{job.seed}"
    predictions_path = job_dir / "predictions.jsonl"
    trace_path = job_dir / "trace.jsonl"
    manifest_path = job_dir / "run_manifest.json"
    if job_dir.exists() and not resume and any(job_dir.iterdir()):
        raise ValueError(f"job output exists; use --resume: {job_dir}")
    job_dir.mkdir(parents=True, exist_ok=True)

    expected_identity = {
        "method_id": job.method_id,
        "model_id": job.model_id,
        "seed": job.seed,
        "dataset_digest": dataset_digest,
        "config_digest": config_digest,
    }
    if resume and manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatches = {
            key: (previous.get(key), value)
            for key, value in expected_identity.items()
            if previous.get(key) != value
        }
        if mismatches:
            raise ValueError(f"resume provenance mismatch: {sorted(mismatches)}")
    existing = _terminal_by_sample(predictions_path) if resume else {}
    manifest = {
        **expected_identity,
        "schema_version": 1,
        "job_id": job.job_id,
        "expected_samples": len(samples),
        "state": "RUNNING",
    }
    _atomic_json(manifest_path, manifest)

    for sample in samples:
        if sample.sample_id in existing:
            continue
        result = method.run(sample, client, seed=job.seed)
        labels = {"A", "B", "C", "D", "E"}
        prediction = (
            str(result.prediction).upper() if result.prediction is not None else None
        )
        parse_ok = (
            result.parse_ok
            and prediction is not None
            and prediction in labels
            and ord(prediction) - ord("A") < sample.option_count
        )
        state = "valid" if parse_ok else "parse_failure"
        record = TerminalRecord(
            sample_id=sample.sample_id,
            state=state,
            prediction=prediction if parse_ok else None,
            gold=sample.answer,
            correct=bool(parse_ok and prediction == sample.answer),
            method_id=job.method_id,
            model_id=job.model_id,
            seed=job.seed,
            raw_response=(
                str(result.calls[-1].get("response"))
                if result.calls and result.calls[-1].get("response") is not None
                else None
            ),
            metadata={
                "parse_ok": result.parse_ok,
                "details": result.details,
                "auxiliary_predictions": result.auxiliary_predictions,
            },
        )
        _append_jsonl(predictions_path, record.to_dict())
        for call in result.calls:
            _append_jsonl(trace_path, {"sample_id": sample.sample_id, **call})

    terminal = _terminal_by_sample(predictions_path)
    selected_rows = [terminal[sample.sample_id] for sample in samples if sample.sample_id in terminal]
    metrics = _metrics(selected_rows)
    usage_rows = [
        Usage.from_mapping(row.get("usage"))
        for row in _read_jsonl(trace_path)
        if isinstance(row.get("usage"), dict)
    ]
    usage = sum_usage(usage_rows).to_dict()
    _atomic_json(job_dir / "metrics.json", metrics)
    _atomic_json(job_dir / "usage.json", usage)
    manifest["state"] = "COMPLETE" if len(selected_rows) == len(samples) else "PARTIAL"
    manifest["processed"] = len(selected_rows)
    _atomic_json(manifest_path, manifest)
    return {"job_dir": str(job_dir), "metrics": metrics, "usage": usage}
