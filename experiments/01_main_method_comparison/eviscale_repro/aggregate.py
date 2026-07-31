from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def _rows(path: Path) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError("prediction rows must be JSON objects")
        values.append(value)
    return values


def aggregate_job(job_dir: Path) -> dict[str, Any]:
    manifest = json.loads((job_dir / "run_manifest.json").read_text(encoding="utf-8"))
    expected = int(manifest.get("expected_samples") or 100)
    rows = _rows(job_dir / "predictions.jsonl")
    sample_ids = [str(row.get("sample_id") or "") for row in rows]
    if len(rows) != expected:
        raise ValueError(f"expected {expected} terminal records, found {len(rows)}")
    if not all(sample_ids) or len(set(sample_ids)) != expected:
        raise ValueError("terminal records must contain unique non-empty sample IDs")
    for row in rows:
        for key in ("method_id", "model_id", "seed"):
            if row.get(key) != manifest.get(key):
                raise ValueError(f"prediction {key} does not match run manifest")
        if row.get("state") not in {"valid", "skipped", "parse_failure"}:
            raise ValueError("prediction contains an invalid terminal state")
    valid = sum(row["state"] == "valid" for row in rows)
    correct = sum(bool(row.get("correct")) for row in rows)
    return {
        "method_id": manifest["method_id"],
        "model_id": manifest["model_id"],
        "seed": int(manifest["seed"]),
        "dataset_digest": manifest.get("dataset_digest"),
        "config_digest": manifest.get("config_digest"),
        "processed": len(rows),
        "valid": valid,
        "skipped": sum(row["state"] == "skipped" for row in rows),
        "parse_failure": sum(row["state"] == "parse_failure" for row in rows),
        "correct": correct,
        "accuracy": correct / valid if valid else 0.0,
    }


def aggregate_jobs(job_dirs: Iterable[Path]) -> dict[str, Any]:
    jobs = [aggregate_job(path) for path in job_dirs]
    provenance = {
        (job.get("dataset_digest"), job.get("config_digest")) for job in jobs
    }
    if len(provenance) > 1:
        raise ValueError("cannot aggregate mixed dataset/config provenance")
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for job in jobs:
        grouped[(job["method_id"], job["model_id"])].append(job)
    summaries = []
    for (method_id, model_id), rows in sorted(grouped.items()):
        rows.sort(key=lambda row: row["seed"])
        accuracies = [float(row["accuracy"]) for row in rows]
        summaries.append(
            {
                "method_id": method_id,
                "model_id": model_id,
                "seeds": [row["seed"] for row in rows],
                "mean_accuracy": statistics.fmean(accuracies),
                "sample_std_accuracy": (
                    statistics.stdev(accuracies) if len(accuracies) >= 2 else 0.0
                ),
                "runs": rows,
            }
        )
    return {"schema_version": 1, "job_count": len(jobs), "groups": summaries}
