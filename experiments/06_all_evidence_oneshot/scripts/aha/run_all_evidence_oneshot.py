#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml

DELIVERY_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(
    os.environ.get("AHA_CORE_ROOT", Path(__file__).resolve().parents[4])
).resolve()
EXPERIMENT_MODULE_ROOT = DELIVERY_ROOT / "eviscale" / "experiments"
for path in (ROOT, EXPERIMENT_MODULE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from eviscale.adapters.registry import create_adapter
from all_evidence_oneshot import (
    paired_reference_comparison,
    prepare_one_shot_request,
    run_one_shot,
    select_first_round_admission,
    summarize_results,
)
from eviscale.runtime import apply_representation_cache, load_representation_cache
from eviscale.vlm_client import OpenRouterVLM


def _path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _payload_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            payload, ensure_ascii=False, sort_keys=True, default=str
        ).encode("utf-8")
    ).hexdigest()


def _rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    output = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if isinstance(payload, dict):
            output.append(payload)
    return output


def _index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    output = {}
    for row in rows:
        sample_id = str(row.get("sample_id") or "")
        if sample_id:
            output[sample_id] = row
    return output


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ).stdout.strip()


def _stats_delta(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> dict[str, int | float]:
    output: dict[str, int | float] = {}
    for key, value in after.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        output[key] = value - float(before.get(key) or 0)
    return output


def _report(
    *,
    rows: list[dict[str, Any]],
    expected_total: int,
    references: Mapping[str, float],
    source_rows: Mapping[str, Mapping[str, Any]],
    client: OpenRouterVLM,
    source_trace: Path,
) -> dict[str, Any]:
    report = summarize_results(
        rows,
        expected_total=expected_total,
        reference_metrics=references,
    )
    report.update({
        "experiment_version": "all-evidence-one-shot-v1",
        "paired_against_aha_v6_strict": paired_reference_comparison(
            rows, source_rows
        ),
        "source_trace": str(source_trace),
        "source_trace_sha256": _sha256(source_trace),
        "llm_calls": client.call_stats(),
    })
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the frozen-EA All-Evidence One-Shot experiment."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    config_bytes = args.config.read_bytes()
    config = yaml.safe_load(config_bytes)
    if not isinstance(config, dict):
        parser.error("experiment config must contain a YAML object")
    if config.get("experiment_version") != "all-evidence-one-shot-v1":
        parser.error("unsupported experiment_version")

    run_id = str(config.get("run_id") or "").strip()
    if not run_id:
        parser.error("config requires run_id")
    artifact_root = _path(
        str(config.get("artifact_root") or "/work/home/PCB_AHA/artifacts")
    )
    run_dir = artifact_root / str(config.get("artifact_tier") or "development") / run_id
    if run_dir.exists() and not args.resume:
        parser.error(f"artifact run already exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    paths = config.get("paths") or {}
    manifest = _path(str(paths["manifest"]))
    signature_cache = _path(str(paths["signature_cache"]))
    image_root = _path(str(paths["image_root"]))
    source_trace = _path(str(paths["source_trace"]))
    source_trace_rows = _rows(source_trace)
    source_by_id = _index(source_trace_rows)

    adapter = create_adapter(str(config.get("task_adapter") or "pcb_bench.task2"))
    problems = list(adapter.dataset_codec.load(manifest))
    schema_version = str(
        config.get("representation_schema_version") or "default"
    )
    cache = load_representation_cache(
        signature_cache,
        adapter_id=adapter.identity,
        adapter_version=str(getattr(adapter, "version", "1")),
        schema_version=schema_version,
    )
    problems = apply_representation_cache(
        problems,
        cache,
        adapter_id=adapter.identity,
        adapter_version=str(getattr(adapter, "version", "1")),
        schema_version=schema_version,
    )
    run_config = config.get("run") or {}
    eval_splits = set(run_config.get("eval_splits") or ["val", "test"])
    evaluation = [problem for problem in problems if problem.split in eval_splits]
    eval_limit = int(run_config.get("eval_limit") or 0)
    if eval_limit:
        evaluation = evaluation[:eval_limit]
    missing_source = [
        problem.sample_id for problem in evaluation
        if problem.sample_id not in source_by_id
    ]
    if missing_source:
        parser.error(f"source trace is missing samples: {missing_source}")

    resolved = dict(config)
    resolved["artifact_directory"] = str(run_dir)
    (run_dir / "config.resolved.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8"
    )
    provenance = {
        "run_id": run_id,
        "experiment_version": "all-evidence-one-shot-v1",
        "git_commit": _git("rev-parse", "HEAD"),
        "git_clean": not bool(_git("status", "--porcelain")),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "manifest_sha256": _sha256(manifest),
        "source_trace_sha256": _sha256(source_trace),
        "model": str(config.get("model") or "qwen/qwen3-vl-30b-a3b-instruct"),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(run_dir / "provenance.json", provenance)
    _write_json(run_dir / "status.json", {"status": "RUNNING"})

    trace_path = run_dir / "trace.jsonl"
    failures_path = run_dir / "failures.jsonl"
    report_path = run_dir / "report.json"
    completed_by_id = _index(_rows(trace_path)) if args.resume else {}
    client = OpenRouterVLM(
        model=provenance["model"],
        image_root=image_root,
        max_inflight=1,
        image_max_edge=int(config.get("image_max_edge") or 1536),
    )
    references = {
        str(key): float(value)
        for key, value in (config.get("reference_metrics") or {}).items()
    }
    input_budget = int(config.get("input_budget") or 12000)
    failures: list[dict[str, Any]] = []

    for index, problem in enumerate(evaluation, 1):
        if problem.sample_id in completed_by_id:
            continue
        print(f"[one-shot] {index}/{len(evaluation)} {problem.sample_id}", flush=True)
        source_row = source_by_id[problem.sample_id]
        before = client.call_stats()
        try:
            admission = select_first_round_admission(source_row)
            request = prepare_one_shot_request(
                problem.to_inference_input(),
                admission,
                input_token_limit=input_budget,
            )
            answer = run_one_shot(client, request)
            gold_answer = (
                problem.gold_answer.answer_id if problem.gold_answer is not None else ""
            )
            row = {
                "sample_id": problem.sample_id,
                "answer": answer,
                "gold_answer": gold_answer,
                "correct": answer == gold_answer,
                "first_round_admission_sha256": _payload_sha256(admission),
                "input_summary": dict(request.diagnostics),
                "llm_calls": _stats_delta(before, client.call_stats()),
            }
            _append_jsonl(trace_path, row)
            completed_by_id[problem.sample_id] = row
        except Exception as error:
            failure = {
                "sample_id": problem.sample_id,
                "error_type": type(error).__name__,
                "error": str(error),
                "llm_calls": _stats_delta(before, client.call_stats()),
            }
            failures.append(failure)
            _append_jsonl(failures_path, failure)
        rows = list(completed_by_id.values()) + [
            {**row, "skipped": True} for row in failures
        ]
        _write_json(
            report_path,
            _report(
                rows=rows,
                expected_total=len(evaluation),
                references=references,
                source_rows=source_by_id,
                client=client,
                source_trace=source_trace,
            ),
        )
        _write_json(run_dir / "status.json", {
            "status": "RUNNING",
            "completed": len(completed_by_id),
            "skipped": len(failures),
            "total": len(evaluation),
        })

    rows = list(completed_by_id.values()) + [
        {**row, "skipped": True} for row in failures
    ]
    report = _report(
        rows=rows,
        expected_total=len(evaluation),
        references=references,
        source_rows=source_by_id,
        client=client,
        source_trace=source_trace,
    )
    _write_json(report_path, report)
    final_status = "COMPLETE" if not failures else "COMPLETE_WITH_SKIPS"
    _write_json(run_dir / "status.json", {
        "status": final_status,
        "completed": len(completed_by_id),
        "skipped": len(failures),
        "total": len(evaluation),
    })
    provenance["finished_at"] = datetime.now(timezone.utc).isoformat()
    _write_json(run_dir / "provenance.json", provenance)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
