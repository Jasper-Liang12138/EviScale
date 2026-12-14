#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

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
from eviscale.contracts import EviScaleResult, ExperienceRecord
from eviscale.evaluation_runner import execute_two_pass
from eviscale.pipeline import EVISCALE_VERSION, CCEA_VERSION, EviScalePipeline
from eviscale.run_state import (
    canonical_success_rows,
    final_failure_rows,
    read_jsonl,
)
from eviscale.runtime import (
    JsonArtifactWriter,
    MemoryExperienceStore,
    SkillBankStore,
    apply_representation_cache,
    load_representation_cache,
)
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


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ).stdout.strip()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def _aggregate_call_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, Any] = {}
    for row in rows:
        stats = row.get("llm_calls")
        if not isinstance(stats, Mapping):
            continue
        for key, value in stats.items():
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                totals[key] = totals.get(key, 0) + value
    return totals


def _attempt_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        sample_id = str(row.get("sample_id") or "")
        if sample_id:
            counts[sample_id] = max(
                counts.get(sample_id, 0), int(row.get("attempt_index") or 0)
            )
    return counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run EviScale Core v6.0.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume an existing run and retry samples without canonical success",
    )
    parser.add_argument(
        "--skip-sample",
        action="append",
        default=[],
        help="record this sample as explicitly skipped",
    )
    args = parser.parse_args(argv)

    config_bytes = args.config.read_bytes()
    payload = yaml.safe_load(config_bytes)
    if not isinstance(payload, dict):
        parser.error("experiment config must contain a YAML object")
    if (
        payload.get("eviscale_version", payload.get("aha_version")) != EVISCALE_VERSION
        or payload.get("ccea_version") != CCEA_VERSION
    ):
        parser.error(
            f"this release requires eviscale_version={EVISCALE_VERSION} and "
            f"ccea_version={CCEA_VERSION}; legacy configs are read-only"
        )

    run_id = str(payload.get("run_id") or "").strip()
    if not run_id:
        parser.error("config requires run_id")
    artifact_root = _path(
        str(payload.get("artifact_root") or "/work/home/EviScale/artifacts")
    )
    artifact_tier = str(payload.get("artifact_tier") or "staging")
    run_dir = artifact_root / artifact_tier / run_id
    if run_dir.exists() and not args.resume:
        parser.error(f"artifact run already exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    paths = payload.get("paths") or {}
    run_config = payload.get("run") or {}
    admission = payload.get("admission") or {}
    adjudication = payload.get("adjudication") or {}
    runtime_config = payload.get("runtime") or {}
    failure_policy = str(
        runtime_config.get("sample_error_policy") or "skip"
    ).strip().lower()
    if failure_policy not in {"skip", "fail"}:
        parser.error("runtime.sample_error_policy must be skip or fail")
    max_attempts = int(runtime_config.get("max_sample_attempts", 2))
    if max_attempts != 2:
        parser.error("EviScale Core v6.0 requires runtime.max_sample_attempts=2")

    manifest = _path(paths["manifest"])
    skill_bank = _path(paths["skill_bank"])
    signature_cache = _path(paths["signature_cache"])
    image_root = _path(paths["image_root"])
    adapter = create_adapter(str(payload.get("task_adapter") or ""))
    eviscale_config = EviScaleConfig(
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

    problems = list(adapter.dataset_codec.load(manifest))
    representation_schema = str(
        payload.get("representation_schema_version") or "default"
    )
    cache = load_representation_cache(
        signature_cache,
        adapter_id=adapter.identity,
        adapter_version=str(getattr(adapter, "version", "1")),
        schema_version=representation_schema,
    )
    problems = apply_representation_cache(
        problems,
        cache,
        adapter_id=adapter.identity,
        adapter_version=str(getattr(adapter, "version", "1")),
        schema_version=representation_schema,
    )
    train = [problem for problem in problems if problem.split == "train"]
    train_limit = int(run_config.get("train_limit", 0))
    if train_limit:
        train = train[:train_limit]
    eval_splits = set(run_config.get("eval_splits") or ["val"])
    evaluation = [problem for problem in problems if problem.split in eval_splits]
    eval_limit = int(run_config.get("eval_limit", 0))
    if eval_limit:
        evaluation = evaluation[:eval_limit]
    requested_ids = [problem.sample_id for problem in evaluation]
    explicit_skip_ids = {str(item) for item in args.skip_sample}

    experiences = [
        ExperienceRecord(
            experience_id=problem.sample_id,
            problem=problem.to_inference_input(),
            answer=problem.gold_answer,
        )
        for problem in train
        if problem.gold_answer is not None
    ]

    resolved_config = dict(payload)
    resolved_config["artifact_directory"] = str(run_dir)
    if not args.resume or not (run_dir / "config.resolved.yaml").exists():
        (run_dir / "config.resolved.yaml").write_text(
            yaml.safe_dump(resolved_config, sort_keys=False), encoding="utf-8"
        )

    skill_bank_payload = json.loads(skill_bank.read_text(encoding="utf-8"))
    configured_builder = str(payload.get("skill_builder") or "")
    if configured_builder and skill_bank_payload.get("builder_id") != configured_builder:
        parser.error("configured skill_builder does not match the Skill Bank artifact")

    provenance_path = run_dir / "provenance.json"
    if args.resume and provenance_path.exists():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    else:
        provenance = {
            "run_id": run_id,
            "eviscale_version": EVISCALE_VERSION,
            "ccea_version": CCEA_VERSION,
            "adapter_id": adapter.identity,
            "adapter_version": str(getattr(adapter, "version", "1")),
            "representation_schema_version": representation_schema,
            "git_commit": _git("rev-parse", "HEAD"),
            "git_clean": not bool(_git("status", "--porcelain")),
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "manifest_sha256": _sha256(manifest),
            "skill_bank_sha256": _sha256(skill_bank),
            "skill_builder_id": str(skill_bank_payload.get("builder_id") or ""),
            "skill_builder_version": str(
                skill_bank_payload.get("builder_version") or ""
            ),
            "model": eviscale_config.model,
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
    _write_json(run_dir / "status.json", {"status": "RUNNING"})
    _write_json(provenance_path, provenance)

    writer = JsonArtifactWriter(run_dir)
    client = OpenRouterVLM(
        model=eviscale_config.model,
        image_root=image_root,
        max_inflight=eviscale_config.concurrency.max_inflight_vlm_calls,
        image_max_edge=1536,
    )
    pipeline = EviScalePipeline(
        adapter=adapter,
        client=client,
        experience_store=MemoryExperienceStore(experiences),
        skill_store=SkillBankStore(skill_bank),
        artifact_writer=writer,
        config=eviscale_config,
    )

    trace_rows = read_jsonl(writer.trace_path)
    success_rows = canonical_success_rows(trace_rows)
    attempts = read_jsonl(writer.attempts_path)
    attempt_counts = _attempt_counts(attempts)
    pending = [
        problem
        for problem in evaluation
        if problem.sample_id not in success_rows
        and problem.sample_id not in explicit_skip_ids
    ]

    try:
        execution = execute_two_pass(
            pending,
            pipeline=pipeline,
            writer=writer,
            existing_success_ids=set(success_rows),
            existing_attempt_counts=attempt_counts,
            failure_policy=failure_policy,
            max_attempts=max_attempts,
        )

        success_rows = canonical_success_rows(read_jsonl(writer.trace_path))
        all_attempts = read_jsonl(writer.attempts_path)
        final_failures = final_failure_rows(
            requested_ids,
            success_rows,
            all_attempts,
        )
        for sample_id in sorted(explicit_skip_ids):
            if sample_id in requested_ids and sample_id not in success_rows:
                final_failures = [
                    row for row in final_failures
                    if row.get("sample_id") != sample_id
                ]
                final_failures.append({
                    "sample_id": sample_id,
                    "outcome": "FAILED",
                    "error_type": "ExplicitSkip",
                    "error": "explicitly skipped by --skip-sample",
                })

        existing_final_skips = {
            str(row.get("sample_id") or "")
            for row in read_jsonl(writer.trace_path)
            if row.get("skipped")
        }
        for failure in final_failures:
            sample_id = str(failure.get("sample_id") or "")
            if sample_id and sample_id not in existing_final_skips:
                writer.write_trace({
                    "sample_id": sample_id,
                    "skipped": True,
                    "skip_reason": (
                        f"{failure.get('error_type')}: {failure.get('error')}"
                    ),
                })
        writer.write_failures(final_failures)

        ordered_results = [
            EviScaleResult.from_dict(success_rows[sample_id])
            for sample_id in requested_ids
            if sample_id in success_rows
        ]
        segment = {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "resume": bool(args.resume),
            "llm_calls": client.call_stats(),
        }
        segments_path = run_dir / "run_segments.jsonl"
        _append_jsonl(segments_path, segment)
        report = pipeline.build_report(ordered_results)
        report["llm_calls"] = _aggregate_call_stats(read_jsonl(segments_path))
        report.update({
            "requested_count": len(requested_ids),
            "completed": len(ordered_results),
            "skipped_count": len(final_failures),
            "skipped": final_failures,
            "sample_error_policy": failure_policy,
            "max_sample_attempts": max_attempts,
            "attempt_count": len(all_attempts),
            "retry_attempt_count": sum(
                int(row.get("pass_index") or 1) > 1 for row in all_attempts
            ),
            "current_execution_attempt_count": execution.attempt_count,
            "current_execution_retry_count": execution.retry_attempt_count,
        })
        writer.write_report(report)
    except Exception as error:
        _write_json(
            run_dir / "status.json",
            {
                "status": "FAILED",
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise

    provenance["finished_at"] = datetime.now(timezone.utc).isoformat()
    provenance["sample_count"] = report["completed"]
    provenance["skipped_count"] = report["skipped_count"]
    _write_json(provenance_path, provenance)
    final_status = "COMPLETE" if not final_failures else "COMPLETE_WITH_SKIPS"
    _write_json(
        run_dir / "status.json",
        {
            "status": final_status,
            "completed": report["completed"],
            "skipped": report["skipped_count"],
        },
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
