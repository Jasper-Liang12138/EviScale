#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml

DELIVERY_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("EVISCALE_ROOT", DELIVERY_ROOT.parents[1])).resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(DELIVERY_ROOT) not in sys.path:
    sys.path.insert(0, str(DELIVERY_ROOT))

from eviscale.adapters.registry import create_adapter
from mixed_all_evidence import (
    paired_reference_comparison,
    prepare_one_shot_request,
    run_one_shot,
    select_first_round_admission,
    summarize_results,
    validate_source_trace_contract,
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


def _successful_source_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Exclude retained failure markers while preserving the raw trace hash."""
    return [row for row in rows if not row.get("skipped")]


def inherited_source_skip(
    *, sample_id: str, source_job_id: str, source_row: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "skipped": True,
        "error_type": "InheritedSourceSkip",
        "error": str(
            source_row.get("skip_reason")
            or "EviScale source sample unavailable"
        ),
        "source_job_id": source_job_id,
        "llm_calls": {},
    }


def _ordered_outcomes(
    sample_ids: list[str],
    successful: Mapping[str, Mapping[str, Any]],
    failed: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return [
        dict(successful.get(sample_id) or failed[sample_id])
        for sample_id in sample_ids
        if sample_id in successful or sample_id in failed
    ]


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


class TransportSettings:
    def __init__(self, provider: str = "openrouter", allow_fallbacks: bool = False):
        self.provider = provider
        self.allow_fallbacks = allow_fallbacks


def _load_transport_config(payload: Mapping[str, Any]) -> TransportSettings:
    provider = str(payload.get("provider") or "openrouter")
    allow_fallbacks = bool(payload.get("allow_fallbacks", False))
    if provider != "openrouter":
        raise ValueError("the delivery adapter requires provider=openrouter")
    if allow_fallbacks:
        raise ValueError("allow_fallbacks must be false")
    return TransportSettings(provider=provider, allow_fallbacks=allow_fallbacks)


def _resolve_run_dir(config: Mapping[str, Any]) -> Path:
    run_id = str(config.get("run_id") or "").strip()
    if not run_id:
        raise ValueError("config requires run_id")
    artifact_root = _path(
        str(
            config.get("artifact_root") or "outputs/mixed_all_evidence"
        )
    )
    return artifact_root / run_id


def _validate_resume_identity(
    expected: Mapping[str, Any], actual: Mapping[str, Any]
) -> None:
    keys = (
        "run_id",
        "config_sha256",
        "git_commit",
        "model",
        "provider",
        "allow_fallbacks",
        "base_seed",
        "source_trace_sha256",
        "source_contract_sha256",
    )
    for key in keys:
        if actual.get(key) != expected.get(key):
            raise ValueError(f"resume {key} mismatch")


def _read_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _stats_delta(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in after.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            output[key] = value - float(before.get(key) or 0)
        elif isinstance(value, list):
            previous = before.get(key)
            previous_items = previous if isinstance(previous, list) else []
            output[key] = [item for item in value if item not in previous_items]
    return output


def _aggregate_llm_calls(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for row in rows:
        stats = row.get("llm_calls")
        if not isinstance(stats, Mapping):
            continue
        for key, value in stats.items():
            if isinstance(value, bool):
                continue
            key = str(key)
            if isinstance(value, (int, float)):
                output[key] = output.get(key, 0) + value
            elif isinstance(value, list):
                merged = output.setdefault(key, [])
                for item in value:
                    if item not in merged:
                        merged.append(item)
    return output


def _report(
    *,
    rows: list[dict[str, Any]],
    expected_total: int,
    references: Mapping[str, float],
    source_rows: Mapping[str, Mapping[str, Any]],
    source_trace: Path,
) -> dict[str, Any]:
    report = summarize_results(
        rows,
        expected_total=expected_total,
        reference_metrics=references,
    )
    report.update({
        "experiment_version": "mixed-all-evidence-v1",
        "paired_against_eviscale_v6_strict": paired_reference_comparison(
            rows, source_rows
        ),
        "source_trace": str(source_trace),
        "source_trace_sha256": _sha256(source_trace),
        "llm_calls": _aggregate_llm_calls(rows),
    })
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run one frozen-EA Mixed/All-Evidence comparison job."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    config_bytes = args.config.read_bytes()
    config = yaml.safe_load(config_bytes)
    if not isinstance(config, dict):
        parser.error("experiment config must contain a YAML object")
    if config.get("experiment_version") != "mixed-all-evidence-v1":
        parser.error("unsupported experiment_version")

    try:
        transport = _load_transport_config(config)
    except ValueError as error:
        parser.error(str(error))

    run_id = str(config.get("run_id") or "").strip()
    if not run_id:
        parser.error("config requires run_id")
    model = str(config.get("model") or "").strip()
    if not model:
        parser.error("config requires model")
    sampling = config.get("sampling") or {}
    if (
        float(sampling.get("temperature", 0.0)) != 0.0
        or float(sampling.get("top_p", 1.0)) != 1.0
    ):
        parser.error("Mixed/All-Evidence sampling temperature/top_p are frozen")
    base_seed = int(config.get("base_seed", sampling.get("seed", 13)))
    if int(sampling.get("seed", base_seed)) != base_seed:
        parser.error("sampling seed must equal base_seed")
    try:
        run_dir = _resolve_run_dir(config)
    except ValueError as error:
        parser.error(str(error))
    if run_dir.exists() and not args.resume:
        parser.error(f"artifact run already exists: {run_dir}")

    paths = config.get("paths") or {}
    manifest = _path(str(paths["manifest"]))
    signature_cache = _path(str(paths["signature_cache"]))
    image_root = _path(str(paths["image_root"]))
    source_trace = _path(str(paths["source_trace"]))
    source_contract_path = _path(str(paths["source_contract"]))
    source_trace_rows = _rows(source_trace)
    source_by_id = _index(_successful_source_rows(source_trace_rows))
    skipped_source_by_id = _index([
        row for row in source_trace_rows if row.get("skipped")
    ])
    try:
        source_contract = _read_json_object(source_contract_path)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))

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
    evaluation_ids = [problem.sample_id for problem in evaluation]
    source_trace_sha256 = _sha256(source_trace)
    source_contract_sha256 = _sha256(source_contract_path)
    try:
        source_validation = validate_source_trace_contract(
            rows=source_trace_rows,
            expected_sample_ids=evaluation_ids,
            actual_trace_sha256=source_trace_sha256,
            contract=source_contract,
            requested_model=model,
            base_seed=base_seed,
        )
    except ValueError as error:
        parser.error(str(error))

    run_dir.mkdir(parents=True, exist_ok=True)
    resolved = dict(config)
    resolved["artifact_directory"] = str(run_dir)
    resolved_path = run_dir / "config.resolved.yaml"
    if not args.resume or not resolved_path.exists():
        resolved_path.write_text(
            yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8"
        )
    resume_identity = {
        "run_id": run_id,
        "git_commit": _git("rev-parse", "HEAD"),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "model": model,
        "provider": transport.provider,
        "allow_fallbacks": transport.allow_fallbacks,
        "base_seed": base_seed,
        "source_trace_sha256": source_trace_sha256,
        "source_contract_sha256": source_contract_sha256,
    }
    provenance_path = run_dir / "provenance.json"
    if args.resume and provenance_path.exists():
        provenance = _read_json_object(provenance_path)
        try:
            _validate_resume_identity(resume_identity, provenance)
        except ValueError as error:
            parser.error(str(error))
    else:
        provenance = {
            **resume_identity,
            "experiment_version": "mixed-all-evidence-v1",
            "git_clean": not bool(_git("status", "--porcelain")),
            "manifest_sha256": _sha256(manifest),
            "source_contract": str(source_contract_path),
            "source_validation": source_validation,
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
    _write_json(provenance_path, provenance)
    _write_json(run_dir / "status.json", {"status": "RUNNING"})

    trace_path = run_dir / "trace.jsonl"
    failures_path = run_dir / "failures.jsonl"
    report_path = run_dir / "report.json"
    existing_trace_rows = _rows(trace_path) if args.resume else []
    completed_by_id = _index([
        row for row in existing_trace_rows if not row.get("skipped")
    ])
    existing_failures = _rows(failures_path) if args.resume else []
    trace_failure_by_id = _index([
        {**row, "skipped": True}
        for row in existing_trace_rows
        if row.get("skipped")
    ])
    logged_failure_by_id = _index([
        {**row, "skipped": True} for row in existing_failures
    ])
    failure_by_id = {**trace_failure_by_id, **logged_failure_by_id}
    for sample_id in completed_by_id:
        failure_by_id.pop(sample_id, None)
    for sample_id, failure in failure_by_id.items():
        if sample_id not in trace_failure_by_id:
            _append_jsonl(trace_path, failure)
        if sample_id not in logged_failure_by_id:
            _append_jsonl(failures_path, failure)

    source_job_id = str(source_validation.get("source_job_id") or "")
    for sample_id in source_validation["skipped_sample_ids"]:
        if sample_id in completed_by_id or sample_id in failure_by_id:
            continue
        inherited = inherited_source_skip(
            sample_id=sample_id,
            source_job_id=source_job_id,
            source_row=skipped_source_by_id[sample_id],
        )
        failure_by_id[sample_id] = inherited
        _append_jsonl(trace_path, inherited)
        _append_jsonl(failures_path, inherited)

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
    token_budgets = config.get("token_budgets") or {}
    answer_tokens = int(token_budgets.get("answer") or 100)
    answer_retry_tokens = int(token_budgets.get("answer_retry") or 300)
    for index, problem in enumerate(evaluation, 1):
        if (
            problem.sample_id in completed_by_id
            or problem.sample_id in failure_by_id
        ):
            continue
        print(f"[one-shot] {index}/{len(evaluation)} {problem.sample_id}", flush=True)
        source_row = source_by_id.get(problem.sample_id)
        if source_row is None:
            raise ValueError(
                f"validated source sample unavailable: {problem.sample_id}"
            )
        before = copy.deepcopy(client.call_stats())
        try:
            admission = select_first_round_admission(source_row)
            request = prepare_one_shot_request(
                problem.to_inference_input(),
                admission,
                input_token_limit=input_budget,
            )
            answer = run_one_shot(
                client,
                request,
                seed=base_seed,
                max_tokens=answer_tokens,
                retry_max_tokens=answer_retry_tokens,
            )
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
                "skipped": True,
                "error_type": type(error).__name__,
                "error": str(error),
                "llm_calls": _stats_delta(before, client.call_stats()),
            }
            failure_by_id[problem.sample_id] = failure
            _append_jsonl(trace_path, failure)
            _append_jsonl(failures_path, failure)
        rows = _ordered_outcomes(
            evaluation_ids, completed_by_id, failure_by_id
        )
        _write_json(
            report_path,
            _report(
                rows=rows,
                expected_total=len(evaluation),
                references=references,
                source_rows=source_by_id,
                source_trace=source_trace,
            ),
        )
        _write_json(run_dir / "status.json", {
            "status": "RUNNING",
            "completed": len(completed_by_id),
            "skipped": len(failure_by_id),
            "total": len(evaluation),
        })

    rows = _ordered_outcomes(evaluation_ids, completed_by_id, failure_by_id)
    report = _report(
        rows=rows,
        expected_total=len(evaluation),
        references=references,
        source_rows=source_by_id,
        source_trace=source_trace,
    )
    _write_json(report_path, report)
    final_status = "COMPLETE" if not failure_by_id else "COMPLETE_WITH_SKIPS"
    _write_json(run_dir / "status.json", {
        "status": final_status,
        "completed": len(completed_by_id),
        "skipped": len(failure_by_id),
        "total": len(evaluation),
    })
    provenance["finished_at"] = datetime.now(timezone.utc).isoformat()
    _write_json(run_dir / "provenance.json", provenance)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
