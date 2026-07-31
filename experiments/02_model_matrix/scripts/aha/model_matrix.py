from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class ModelExperiment:
    key: str
    label: str
    model: str
    run_id: str
    config_name: str
    proxy_required: bool = False


MODEL_EXPERIMENTS = (
    ModelExperiment(
        key="qwen3_vl_8b",
        label="Qwen3-VL-8B-Instruct",
        model="qwen/qwen3-vl-8b-instruct",
        run_id="task2_aha_core_v6_eval100_qwen3_vl_8b_v2",
        config_name="task2_aha_core_v6_eval100_qwen3_vl_8b.yaml",
    ),
    ModelExperiment(
        key="qwen3_vl_235b_a22b",
        label="Qwen3-VL-235B-A22B-Instruct",
        model="qwen/qwen3-vl-235b-a22b-instruct",
        run_id="task2_aha_core_v6_eval100_qwen3_vl_235b_a22b_v2",
        config_name="task2_aha_core_v6_eval100_qwen3_vl_235b_a22b.yaml",
    ),
    ModelExperiment(
        key="gpt5_nano",
        label="GPT-5-nano",
        model="openai/gpt-5-nano",
        run_id="task2_aha_core_v6_eval100_gpt5_nano_v2",
        config_name="task2_aha_core_v6_eval100_gpt5_nano.yaml",
        proxy_required=True,
    ),
    ModelExperiment(
        key="gemini_2_5_flash_lite",
        label="Gemini-2.5-Flash-Lite",
        model="google/gemini-2.5-flash-lite",
        run_id="task2_aha_core_v6_eval100_gemini_2_5_flash_lite_v2",
        config_name="task2_aha_core_v6_eval100_gemini_2_5_flash_lite.yaml",
        proxy_required=True,
    ),
    ModelExperiment(
        key="llama4_maverick",
        label="LLaMA-4-Maverick",
        model="meta-llama/llama-4-maverick",
        run_id="task2_aha_core_v6_eval100_llama4_maverick_v2",
        config_name="task2_aha_core_v6_eval100_llama4_maverick.yaml",
    ),
)


def process_environment(
    experiment: ModelExperiment,
    *,
    proxy_url: str | None,
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    environment = dict(base or os.environ)
    proxy_keys = (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    )
    if not experiment.proxy_required:
        for key in proxy_keys:
            environment.pop(key, None)
        return environment
    if not proxy_url:
        raise ValueError(f"{experiment.label} requires --proxy-url")
    environment.update({key: proxy_url for key in proxy_keys})
    return environment


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return rows
    for line in lines:
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _answer_id(value: Any) -> str:
    if isinstance(value, Mapping):
        return str(value.get("answer_id") or "")
    return str(value or "")


def _canonical_success(rows: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    canonical: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        sample_id = str(row.get("sample_id") or "")
        if (
            sample_id
            and not row.get("skipped")
            and isinstance(row.get("decision"), Mapping)
            and isinstance(row.get("hypotheses"), Mapping)
        ):
            canonical[sample_id] = row
    return canonical


def summarize_artifact(run_dir: Path, *, expected: int = 100) -> dict[str, Any]:
    rows = _canonical_success(read_jsonl(run_dir / "trace.jsonl"))
    attempts = read_jsonl(run_dir / "attempts.jsonl")
    status_payload = read_json(run_dir / "status.json")
    completed = len(rows)
    strict_correct = 0
    oracle_correct = 0
    source_correct = {source: 0 for source in ("baseline", "raw", "skill")}
    source_active = {source: 0 for source in source_correct}
    evidence_resolved = 0
    forced_choice = 0
    contrastive = 0
    audit_triggers = 0
    audit_recoveries = 0
    schema_downgrades = 0

    for row in rows.values():
        gold = _answer_id(row.get("gold_answer"))
        decision = row.get("decision") or {}
        final_answer = _answer_id(decision.get("final_answer"))
        strict_correct += int(bool(gold) and final_answer == gold)
        decision_status = str(decision.get("status") or "")
        evidence_resolved += int(decision_status == "RESOLVED_BY_EVIDENCE")
        forced_choice += int(decision_status == "RESOLVED_BY_FORCED_CHOICE")
        contrastive += int(decision_status == "RESOLVED_BY_CONTRASTIVE")

        candidate_answers: list[str] = []
        hypotheses = row.get("hypotheses") or {}
        for source in source_correct:
            hypothesis = hypotheses.get(source) or {}
            answer = _answer_id(hypothesis.get("locked_answer"))
            if answer:
                source_active[source] += 1
                source_correct[source] += int(answer == gold)
                candidate_answers.append(answer)
        oracle_correct += int(bool(gold) and gold in candidate_answers)

        adjudication = row.get("adjudication") or {}
        audit_loop = adjudication.get("audit_loop") or {}
        triggered = bool(audit_loop.get("retry_triggered"))
        audit_triggers += int(triggered)
        rounds = adjudication.get("audit_rounds") or []
        if triggered and rounds:
            final_statuses = (rounds[-1].get("bundle_statuses") or {}).values()
            audit_recoveries += int(any(status in {"FULL", "PARTIAL"} for status in final_statuses))
        verdicts = adjudication.get("clause_verdicts") or {}
        schema_downgrades += sum(
            int(str(verdict.get("nei_reason") or "") == "SCHEMA_DOWNGRADE")
            for verdict in verdicts.values()
            if isinstance(verdict, Mapping)
        )

    attempt_failures = sum(row.get("outcome") == "FAILED" for row in attempts)
    retry_attempts = sum(int(row.get("pass_index") or 1) > 1 for row in attempts)
    status = str(status_payload.get("status") or ("RUNNING" if run_dir.exists() else "PENDING"))
    return {
        "status": status,
        "completed": completed,
        "expected": expected,
        "strict_correct": strict_correct,
        "oracle_correct": oracle_correct,
        "source_correct": source_correct,
        "source_active": source_active,
        "evidence_resolved": evidence_resolved,
        "forced_choice": forced_choice,
        "contrastive": contrastive,
        "audit_triggers": audit_triggers,
        "audit_recoveries": audit_recoveries,
        "schema_downgrades": schema_downgrades,
        "attempt_failures": attempt_failures,
        "retry_attempts": retry_attempts,
        "skipped": int(status_payload.get("skipped") or 0),
    }
