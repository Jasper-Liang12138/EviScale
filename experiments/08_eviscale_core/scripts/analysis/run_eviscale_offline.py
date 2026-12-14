#!/usr/bin/env python3
"""Freeze the formal registry and run E03/E06/E07 offline analyses."""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eviscale.adapters.registry import create_adapter  # noqa: E402
from eviscale.contracts import (  # noqa: E402
    AtomicEvidence,
    ClauseLogic,
    OptionClause,
    QueryPolarity,
    QuestionSemantics,
)
from eviscale.prompting import CCEAPromptMask, PromptComposer  # noqa: E402

from eviscale_core_experiments import (  # noqa: E402
    SOURCES,
    TokenCounter,
    aligned_delta,
    bootstrap_delta,
    bootstrap_indices,
    candidate_set,
    candidate_slots,
    digest_payload,
    load_registry,
    majority_record,
    normalize_answer,
    read_jsonl,
    selection_metrics,
    sha256_file,
    shared_atomic_evidence,
    summarize_majority,
    summarize_usage,
    validate_registry,
    write_json,
    write_jsonl,
)


DEFAULT_OUTPUT = Path(
    "/work/home/EviScale/artifacts/analysis/"
    "eviscale_core_e02_e03_e06_e07_v1"
)


def cached_semantics(
    row: Mapping[str, Any],
) -> tuple[QuestionSemantics, dict[str, list[OptionClause]]]:
    adjudication = row.get("adjudication") or {}
    specification = adjudication.get("semantic_spec") or {}
    question = specification.get("question") or {}
    semantics = QuestionSemantics(
        QueryPolarity(str(question.get("polarity") or "SELECT_TRUE")),
        str(question.get("polarity_rule") or "cached_trace"),
    )
    raw_clauses = specification.get("clauses") or adjudication.get("clauses") or {}
    clauses = {}
    for answer, values in raw_clauses.items():
        clauses[str(answer)] = [
            OptionClause(
                clause_id=str(item.get("clause_id") or ""),
                answer=str(item.get("answer") or answer),
                text=str(item.get("text") or ""),
                logic=ClauseLogic(str(item.get("logic") or "ATOMIC")),
                source_start=int(item.get("source_start") or 0),
                source_end=int(item.get("source_end") or 0),
            )
            for item in values or []
            if isinstance(item, Mapping) and item.get("clause_id")
        ]
    return semantics, clauses


def required_clause_ids(
    answer: str,
    clauses: Mapping[str, Sequence[OptionClause]],
) -> list[str]:
    answers = "ABCD" if answer == "E" else (answer,)
    return [
        clause.clause_id
        for option in answers
        for clause in clauses.get(option, [])
        if clause.clause_id
    ]


def prompt_evidence(
    evidence: Sequence[Mapping[str, Any]],
) -> list[AtomicEvidence]:
    output = []
    for item in evidence:
        metadata = dict(item.get("metadata") or {})
        for key in (
            "canonical_proposal_id",
            "member_ids",
            "source_evidence_ids",
            "original_atomic_evidence_id",
        ):
            metadata.pop(key, None)
        if "skill_id" in metadata:
            metadata["procedure_id"] = metadata.pop("skill_id")
        evidence_type = {
            "RAW_TRANSFER": "TRANSFER_RELATION",
            "SKILL_APPLICATION": "PROCEDURE_APPLICATION",
        }.get(
            str(item.get("evidence_type") or "VISUAL_FACT").upper(),
            str(item.get("evidence_type") or "VISUAL_FACT"),
        )
        output.append(
            AtomicEvidence(
                evidence_id=str(item.get("evidence_id") or ""),
                text=str(item.get("text") or ""),
                dimension=str(item.get("dimension") or ""),
                proposed_by=[],
                evidence_type=evidence_type,
                metadata=metadata,
            )
        )
    return output


def load_problem_map(manifest_path: Path) -> tuple[Any, dict[str, Any]]:
    adapter = create_adapter("pcb_bench.task2")
    problems = adapter.dataset_codec.load(manifest_path)
    return adapter, {problem.sample_id: problem for problem in problems}


def freeze_registry(
    registry_path: Path,
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    registry = load_registry(registry_path)
    canonical, integrity = validate_registry(registry)
    registry_dir = output_root / "registry"
    registry_dir.mkdir(parents=True, exist_ok=True)
    frozen_path = registry_dir / "formal_run_registry.yaml"
    shutil.copyfile(registry_path, frozen_path)
    frozen_path.chmod(0o444)
    write_jsonl(
        registry_dir / "canonical_record_manifest.jsonl",
        integrity.pop("canonical_record_manifest"),
    )
    write_json(registry_dir / "data_integrity_report.json", integrity)
    if integrity["status"] != "VALID":
        raise RuntimeError("formal registry integrity validation failed")
    return registry, canonical


def run_e07(
    registry: Mapping[str, Any],
    canonical: Mapping[str, list[dict[str, Any]]],
    output_root: Path,
) -> dict[str, Any]:
    records = []
    for run in registry.get("runs", []):
        if not run.get("enabled", True):
            continue
        if "e07" not in set(run.get("analyses") or []):
            continue
        for row in canonical[str(run["run_id"])]:
            records.append(majority_record(row, run=run))
    records.sort(key=lambda row: (row["run_id"], row["sample_id"]))
    summary = summarize_majority(records)
    expected_runs = int((registry.get("e07") or {}).get("expected_runs") or 0)
    actual_runs = len({str(row["run_id"]) for row in records})
    summary["status"] = (
        "COMPLETE"
        if not expected_runs or actual_runs == expected_runs
        else "PARTIAL_WAITING_FORMAL_RUNS"
    )
    summary["expected_run_count"] = expected_runs or actual_runs
    summary["actual_run_count"] = actual_runs
    directory = output_root / "e07_majority_ties"
    write_jsonl(directory / "majority_ties.jsonl", records)
    write_json(directory / "majority_ties_summary.json", summary)
    return summary


def _prompt_payload(prompt: str) -> dict[str, Any]:
    payload, _ = json.JSONDecoder().raw_decode(prompt)
    if not isinstance(payload, dict):
        raise ValueError("Verifier prompt does not begin with an object")
    return payload


def _usage_record_from_call(
    call: Mapping[str, Any],
    *,
    source_row: Mapping[str, Any],
    run_id: str,
    model_id: str,
    verifier_seed: int,
    trace_sha256: str,
    config_sha256: str,
    counter: TokenCounter,
) -> dict[str, Any]:
    request = call.get("request") or {}
    payload = _prompt_payload(str(request.get("prompt") or ""))
    source = str(call.get("source") or "")
    slot = next(
        (
            item
            for item in candidate_slots(source_row)
            if item["slot_id"] == source
        ),
        {},
    )
    usage = call.get("usage") or (call.get("diagnostics") or {}).get("usage")
    provider_input = (
        usage.get("prompt_tokens") if isinstance(usage, Mapping) else None
    )
    provider_output = (
        usage.get("completion_tokens") if isinstance(usage, Mapping) else None
    )
    if provider_input is not None:
        input_tokens = int(provider_input)
        output_tokens = (
            int(provider_output) if provider_output is not None else None
        )
        token_basis = "provider_reported"
    else:
        input_tokens = counter.count(
            f"{request.get('system') or ''}\n{request.get('prompt') or ''}"
        )
        output_text = str(call.get("raw_response") or "")
        if not output_text and isinstance(call.get("payload"), Mapping):
            output_text = json.dumps(call["payload"], ensure_ascii=False)
        output_tokens = counter.count(output_text) if output_text else None
        token_basis = "tokenizer_estimated"
    gold = normalize_answer(source_row.get("gold_answer"))
    final = normalize_answer((source_row.get("decision") or {}).get("final_answer"))
    return {
        "sample_id": str(source_row.get("sample_id") or ""),
        "model_id": model_id,
        "seed": verifier_seed,
        "condition": "local_atomic",
        "run_id": run_id,
        "candidate_id": slot.get("candidate_id"),
        "clause_id": call.get("clause_id"),
        "final_answer": final,
        "gold_answer": gold,
        "evidence_item_count": len(payload.get("atomic_evidence") or []),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "token_basis": token_basis,
        "tokenizer_revision": counter.revision,
        "input_trace_sha256": trace_sha256,
        "input_config_sha256": config_sha256,
    }


def _shared_usage_records(
    source_rows: Sequence[Mapping[str, Any]],
    *,
    dependency: Mapping[str, Any],
    counter: TokenCounter,
) -> list[dict[str, Any]]:
    adapter, problem_by_id = load_problem_map(Path(dependency["manifest_path"]))
    composer = PromptComposer(adapter)
    records = []
    for row in source_rows:
        sample_id = str(row.get("sample_id") or "")
        query = problem_by_id[sample_id].to_inference_input()
        _, clauses = cached_semantics(row)
        active_answers = candidate_set(row)
        mask = CCEAPromptMask.create(query, active_answers, clauses, opaque=True)
        evidence = shared_atomic_evidence(row)
        typed_evidence = prompt_evidence(evidence)
        by_id = {
            clause.clause_id: clause
            for values in clauses.values()
            for clause in values
        }
        required = sorted(
            {
                clause_id
                for answer in active_answers
                for clause_id in required_clause_ids(answer, clauses)
            }
        )
        for clause_id in required:
            clause = by_id[clause_id]
            system, prompt = composer.clause_verifier(
                typed_evidence,
                clause,
                mask=mask,
            )
            verdict = (
                (row.get("adjudication") or {}).get("clause_verdicts") or {}
            ).get(clause_id)
            output_text = (
                json.dumps(verdict, ensure_ascii=False)
                if isinstance(verdict, Mapping)
                else ""
            )
            records.append(
                {
                    "sample_id": sample_id,
                    "model_id": dependency["model_id"],
                    "seed": dependency["verifier_seed"],
                    "condition": "shared_atomic",
                    "run_id": dependency["run_id"],
                    "candidate_id": sorted(
                        slot["candidate_id"]
                        for slot in candidate_slots(row)
                        if slot.get("answer") in active_answers
                    ),
                    "clause_id": clause_id,
                    "final_answer": normalize_answer(
                        (row.get("decision") or {}).get("final_answer")
                    ),
                    "gold_answer": normalize_answer(row.get("gold_answer")),
                    "evidence_item_count": len(evidence),
                    "input_tokens": counter.count(f"{system}\n{prompt}"),
                    "output_tokens": (
                        counter.count(output_text) if output_text else None
                    ),
                    "token_basis": "tokenizer_estimated",
                    "tokenizer_revision": counter.revision,
                    "input_trace_sha256": dependency["trace_sha256"],
                    "input_config_sha256": dependency["config_sha256"],
                }
            )
    return records


def run_e06(
    registry: Mapping[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    dependencies = (registry.get("dependencies") or {}).get(
        "evidence_sharing", []
    )
    records = []
    for dependency in dependencies:
        trace_path = Path(dependency["trace_path"])
        source_rows = read_jsonl(trace_path)
        if len({str(row.get("sample_id") or "") for row in source_rows}) != 100:
            raise ValueError(f"E06 source trace is not 100/100: {trace_path}")
        source_by_id = {
            str(row.get("sample_id") or ""): row for row in source_rows
        }
        counter = TokenCounter(str(dependency["tokenizer_revision"]))
        for seed_run in dependency.get("seed_runs", []):
            for call in read_jsonl(Path(seed_run["model_calls_path"])):
                if call.get("condition") != "private_evidence":
                    continue
                sample_id = str(call.get("sample_id") or "")
                if sample_id not in source_by_id:
                    raise ValueError(f"unknown Local call sample: {sample_id}")
                records.append(
                    _usage_record_from_call(
                        call,
                        source_row=source_by_id[sample_id],
                        run_id=str(seed_run["run_id"]),
                        model_id=str(dependency["model_id"]),
                        verifier_seed=int(seed_run["verifier_seed"]),
                        trace_sha256=str(dependency["trace_sha256"]),
                        config_sha256=str(dependency["config_sha256"]),
                        counter=counter,
                    )
                )
        records.extend(
            _shared_usage_records(
                source_rows,
                dependency={
                    **dependency,
                    "run_id": dependency["shared_run_id"],
                    "verifier_seed": dependency["shared_verifier_seed"],
                },
                counter=counter,
            )
        )

    quantity_calls = (
        (registry.get("dependencies") or {}).get("quantity_control_calls")
        or []
    )
    for path_value in quantity_calls:
        for row in read_jsonl(Path(path_value)):
            if row.get("logical_call_success") is not True:
                continue
            records.append(
                {
                    key: row.get(key)
                    for key in (
                        "sample_id",
                        "model_id",
                        "seed",
                        "condition",
                        "run_id",
                        "candidate_id",
                        "clause_id",
                        "final_answer",
                        "gold_answer",
                        "evidence_item_count",
                        "input_tokens",
                        "output_tokens",
                        "token_basis",
                        "tokenizer_revision",
                        "input_trace_sha256",
                        "input_config_sha256",
                    )
                }
            )
    records.sort(
        key=lambda row: (
            str(row.get("condition")),
            str(row.get("run_id")),
            str(row.get("sample_id")),
            str(row.get("candidate_id")),
            str(row.get("clause_id")),
        )
    )
    summary = {
        "status": "COMPLETE",
        "statistics": summarize_usage(records),
        "provider_and_estimated_separated": True,
        "provider_missing_is_not_replayed": True,
    }
    expected_conditions = {
        "local_atomic",
        "shared_atomic",
        "quantity_controlled_local",
        "quantity_controlled_shared",
    }
    present_conditions = {
        str(row.get("condition") or "") for row in records
    }
    missing_conditions = sorted(expected_conditions - present_conditions)
    if missing_conditions:
        summary["status"] = "PARTIAL_WAITING_FOR_E02"
    summary["missing_conditions"] = missing_conditions
    directory = output_root / "e06_evidence_usage"
    write_jsonl(directory / "evidence_usage_records.jsonl", records)
    write_json(directory / "evidence_usage_summary.json", summary)
    return summary


def _per_sample_mean(
    values: Sequence[Mapping[str, float]],
) -> dict[str, float]:
    if not values:
        raise ValueError("mean requires one or more aligned mappings")
    sample_ids = set(values[0])
    if any(set(item) != sample_ids for item in values[1:]):
        raise ValueError("configuration records are not sample-aligned")
    return {
        sample_id: sum(item[sample_id] for item in values) / len(values)
        for sample_id in sorted(sample_ids)
    }


def _dual_axis_cells(root: Path) -> dict[str, list[dict[str, Any]]]:
    manifest = json.loads(
        (root / "subset_manifest.json").read_text(encoding="utf-8")
    )
    cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in manifest:
        path = root / "subset_traces" / f"{item['subset_id']}.jsonl"
        cells[str(item["config"])].append(
            {
                "configuration": item,
                "rows": read_jsonl(path),
            }
        )
    return cells


def _gold_map(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    return {
        str(row.get("sample_id") or ""): str(
            normalize_answer(row.get("gold_answer")) or ""
        )
        for row in rows
    }


def _condition_metric(
    path: Path,
    *,
    gold_by_sample: Mapping[str, str],
    field: str,
) -> dict[str, float]:
    metrics = selection_metrics(read_jsonl(path), gold_by_sample)
    return {sample_id: values[field] for sample_id, values in metrics.items()}


def run_e03(
    registry: Mapping[str, Any],
    canonical: Mapping[str, list[dict[str, Any]]],
    output_root: Path,
) -> dict[str, Any]:
    comparisons: dict[str, dict[str, Any]] = {}
    replicate_arrays: dict[str, list[float]] = {}
    reference_sample_ids = sorted(
        {
            str(row.get("sample_id") or "")
            for rows in canonical.values()
            for row in rows
        }
    )
    if len(reference_sample_ids) != 100:
        raise ValueError(
            "E03 requires exactly 100 aligned formal sample IDs"
        )
    for run_id, rows in canonical.items():
        run_sample_ids = {
            str(row.get("sample_id") or "") for row in rows
        }
        if run_sample_ids != set(reference_sample_ids):
            raise ValueError(f"E03 formal run is not sample-aligned: {run_id}")
    synchronized_indices = bootstrap_indices(100, replicates=10_000, seed=13)

    main_runs = [
        run
        for run in registry.get("runs", [])
        if run.get("enabled", True)
        and "e03_main" in set(run.get("analyses") or [])
    ]
    expected_models = int(
        ((registry.get("e03") or {}).get("expected_main_models") or 5)
    )
    if len(main_runs) != expected_models:
        comparisons["main_full_minus_direct_accuracy"] = {
            "status": "WAITING_FOR_FORMAL_RUNS",
            "expected_model_count": expected_models,
            "available_model_count": len(main_runs),
            "run_ids": [run["run_id"] for run in main_runs],
        }
    else:
        deltas_by_model = []
        for run in main_runs:
            model_delta = {}
            for row in canonical[str(run["run_id"])]:
                sample_id = str(row.get("sample_id") or "")
                gold = normalize_answer(row.get("gold_answer"))
                direct = next(
                    (
                        slot.get("answer")
                        for slot in candidate_slots(row)
                        if slot["slot_id"] == "baseline"
                    ),
                    None,
                )
                final = normalize_answer(
                    (row.get("decision") or {}).get("final_answer")
                )
                model_delta[sample_id] = float(final == gold) - float(
                    direct == gold
                )
            deltas_by_model.append(model_delta)
        per_sample = _per_sample_mean(deltas_by_model)
        result, draws = bootstrap_delta(
            per_sample,
            draw_indices=synchronized_indices,
        )
        result.update(
            {
                "status": "COMPLETE",
                "metric": "accuracy",
                "left": "main_full",
                "right": "direct",
                "aggregation": "model_equal_then_sample_bootstrap",
                "run_ids": [run["run_id"] for run in main_runs],
            }
        )
        comparisons["main_full_minus_direct_accuracy"] = result
        replicate_arrays["main_full_minus_direct_accuracy"] = draws

    dual_axis_root_value = (
        (registry.get("dependencies") or {}).get("dual_axis_root")
    )
    if dual_axis_root_value:
        cells = _dual_axis_cells(Path(dual_axis_root_value))
        candidate_left = []
        candidate_right = []
        evidence_left = []
        evidence_right = []
        for item in cells.get("k3_e1", []):
            metrics = selection_metrics(item["rows"])
            candidate_left.append(
                {sample_id: row["coverage"] for sample_id, row in metrics.items()}
            )
            evidence_right.append(
                {sample_id: row["regret"] for sample_id, row in metrics.items()}
            )
        for item in cells.get("k1_e1", []):
            metrics = selection_metrics(item["rows"])
            candidate_right.append(
                {sample_id: row["coverage"] for sample_id, row in metrics.items()}
            )
        for item in cells.get("k3_e3", []):
            metrics = selection_metrics(item["rows"])
            evidence_left.append(
                {sample_id: row["regret"] for sample_id, row in metrics.items()}
            )
        candidate_delta = aligned_delta(
            _per_sample_mean(candidate_left),
            _per_sample_mean(candidate_right),
            comparison_id="candidate_kc3_minus_kc1_coverage",
        )
        result, draws = bootstrap_delta(
            candidate_delta,
            draw_indices=synchronized_indices,
        )
        result.update(
            {
                "status": "COMPLETE",
                "metric": "coverage",
                "left": "k_c=3,k_E=1",
                "right": "k_c=1,k_E=1",
                "configuration_weighting": "equal_within_cell",
            }
        )
        comparisons["candidate_kc3_minus_kc1_coverage"] = result
        replicate_arrays["candidate_kc3_minus_kc1_coverage"] = draws
        evidence_delta = aligned_delta(
            _per_sample_mean(evidence_left),
            _per_sample_mean(evidence_right),
            comparison_id="evidence_ke3_minus_ke1_regret",
        )
        result, draws = bootstrap_delta(
            evidence_delta,
            draw_indices=synchronized_indices,
        )
        result.update(
            {
                "status": "COMPLETE",
                "metric": "selection_regret",
                "left": "k_c=3,k_E=3",
                "right": "k_c=3,k_E=1",
                "configuration_weighting": "equal_within_cell",
            }
        )
        comparisons["evidence_ke3_minus_ke1_regret"] = result
        replicate_arrays["evidence_ke3_minus_ke1_regret"] = draws
    else:
        for comparison_id in (
            "candidate_kc3_minus_kc1_coverage",
            "evidence_ke3_minus_ke1_regret",
        ):
            comparisons[comparison_id] = {"status": "WAITING_FOR_DUAL_AXIS"}

    evidence_dependencies = (
        (registry.get("dependencies") or {}).get("evidence_sharing", [])
    )
    shared_values = []
    local_values = []
    sharing_run_ids = []
    for dependency in evidence_dependencies:
        source_rows = read_jsonl(Path(dependency["trace_path"]))
        gold = _gold_map(source_rows)
        for seed_run in dependency.get("seed_runs", []):
            local_values.append(
                _condition_metric(
                    Path(seed_run["local_records_path"]),
                    gold_by_sample=gold,
                    field="regret",
                )
            )
            shared_values.append(
                _condition_metric(
                    Path(seed_run["shared_records_path"]),
                    gold_by_sample=gold,
                    field="regret",
                )
            )
            sharing_run_ids.append(seed_run["run_id"])
    if shared_values:
        delta = aligned_delta(
            _per_sample_mean(shared_values),
            _per_sample_mean(local_values),
            comparison_id="shared_minus_local_regret",
        )
        result, draws = bootstrap_delta(
            delta,
            draw_indices=synchronized_indices,
        )
        result.update(
            {
                "status": "COMPLETE",
                "metric": "selection_regret",
                "left": "shared_atomic",
                "right": "local_atomic",
                "seed_weighting": "equal_within_sample",
                "run_ids": sharing_run_ids,
            }
        )
        comparisons["shared_minus_local_regret"] = result
        replicate_arrays["shared_minus_local_regret"] = draws
    else:
        comparisons["shared_minus_local_regret"] = {
            "status": "WAITING_FOR_EVIDENCE_SHARING"
        }

    quantity_records_path = (
        (registry.get("dependencies") or {}).get("quantity_control_records")
    )
    if quantity_records_path and Path(quantity_records_path).exists():
        rows = read_jsonl(Path(quantity_records_path))
        by_seed: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for row in rows:
            by_seed[str(row.get("seed"))].append(row)
        local_values = []
        shared_values = []
        for seed_rows in by_seed.values():
            local_values.append(
                {
                    str(row["sample_id"]): float(
                        (row.get("local") or {}).get("selection_regret")
                    )
                    for row in seed_rows
                }
            )
            shared_values.append(
                {
                    str(row["sample_id"]): float(
                        (row.get("shared") or {}).get("selection_regret")
                    )
                    for row in seed_rows
                }
            )
        delta = aligned_delta(
            _per_sample_mean(shared_values),
            _per_sample_mean(local_values),
            comparison_id="quantity_shared_minus_local_regret",
        )
        result, draws = bootstrap_delta(
            delta,
            draw_indices=synchronized_indices,
        )
        result.update(
            {
                "status": "COMPLETE",
                "metric": "selection_regret",
                "left": "quantity_controlled_shared",
                "right": "quantity_controlled_local",
                "seed_weighting": "equal_within_sample",
            }
        )
        comparisons["quantity_shared_minus_local_regret"] = result
        replicate_arrays["quantity_shared_minus_local_regret"] = draws
    else:
        comparisons["quantity_shared_minus_local_regret"] = {
            "status": "WAITING_FOR_E02"
        }

    comparisons["drs_minus_mixed_coverage"] = {
        "status": "WAITING_FOR_E01"
    }
    complete_count = sum(
        value.get("status") == "COMPLETE" for value in comparisons.values()
    )
    status = (
        "FROZEN_COMPLETE"
        if complete_count == 6
        else "PARTIAL_WAITING_DEPENDENCIES"
    )
    payload = {
        "status": status,
        "comparison_count": 6,
        "complete_comparison_count": complete_count,
        "comparisons": comparisons,
    }
    directory = output_root / "e03_paired_ci"
    write_json(directory / "paired_ci_results.json", payload)
    write_json(
        directory / "dependency_status.json",
        {
            comparison_id: result["status"]
            for comparison_id, result in comparisons.items()
        },
    )
    if replicate_arrays:
        import numpy as np

        np.savez_compressed(
            directory / "bootstrap_replicates.npz",
            sample_ids=np.asarray(reference_sample_ids, dtype=str),
            bootstrap_indices=np.asarray(synchronized_indices, dtype=int),
            **{
                key: np.asarray(value, dtype=float)
                for key, value in replicate_arrays.items()
            },
        )
    return payload


def write_report(
    output_root: Path,
    *,
    registry_status: str,
    e02: Mapping[str, Any] | None,
    e03: Mapping[str, Any] | None,
    e06: Mapping[str, Any] | None,
    e07: Mapping[str, Any] | None,
) -> None:
    e02_status = str((e02 or {}).get("status") or "NOT_RUN")
    lines = [
        "# EviScale E02 / E03 / E06 / E07",
        "",
        "## Material Passport",
        "",
        "- Origin Mode: Experiment Execution",
        "- Date: 2026-07-25",
        "- Verification Status: ANALYZED",
        "- Base Commit: `704cc114bfcb0b642290a0dc97f8dae9b00763f6`",
        "",
        "## Status",
        "",
        f"- Registry: `{registry_status}`",
        f"- E02: `{e02_status}`",
        f"- E03: `{(e03 or {}).get('status', 'NOT_RUN')}`",
        f"- E06: `{(e06 or {}).get('status', 'NOT_RUN')}`",
        f"- E07: `{(e07 or {}).get('status', 'NOT_RUN')}`",
        "",
    ]
    if e02:
        seed_summaries = list((e02.get("by_seed") or {}).values())
        local_accuracy = statistics.fmean(
            float(item["local"]["accuracy"]) for item in seed_summaries
        )
        shared_accuracy = statistics.fmean(
            float(item["shared"]["accuracy"]) for item in seed_summaries
        )
        local_regret = statistics.fmean(
            float(item["local"]["selection_regret"])
            for item in seed_summaries
        )
        shared_regret = statistics.fmean(
            float(item["shared"]["selection_regret"])
            for item in seed_summaries
        )
        matching = e02.get("matching") or {}
        lines.extend(
            [
                "## E02 Quantity Control",
                "",
                f"- Local Accuracy: {100 * local_accuracy:.2f}%",
                f"- Shared Accuracy: {100 * shared_accuracy:.2f}%",
                f"- Local Selection Regret: {100 * local_regret:.2f}%",
                f"- Shared Selection Regret: {100 * shared_regret:.2f}%",
                "- Shared - Local Regret: "
                f"{100 * (shared_regret - local_regret):+.2f} pp",
                f"- Pair Count: {int(matching.get('pair_count') or 0)}",
                f"- Symmetric q=0 Count: "
                f"{int(matching.get('q_zero_count') or 0)}",
                f"- Item Count Equal: "
                f"`{bool(matching.get('item_count_equal'))}`",
                f"- Same Token Band: "
                f"`{bool(matching.get('same_token_band'))}`",
                "",
            ]
        )
    if e07:
        lines.extend(
            [
                "## E07 Majority",
                "",
                f"- Tie Rate: {100 * float(e07['tie_rate']):.2f}%",
                f"- No-vote Rate: {100 * float(e07['no_vote_rate']):.2f}%",
                f"- Majority Accuracy: {100 * float(e07['majority_accuracy']):.2f}%",
                "",
            ]
        )
    if e06:
        lines.extend(["## E06 Evidence Usage", ""])
        for condition in ("local_atomic", "shared_atomic"):
            matching = [
                value
                for value in e06["statistics"].values()
                if value["condition"] == condition
            ]
            for value in matching:
                items = value["evidence_item_count"]["mean"]
                tokens = value["input_tokens"]["mean"]
                lines.append(
                    f"- `{condition}` ({value['token_basis']}): "
                    f"mean items={items:.2f}, mean input tokens={tokens:.2f}"
                )
        if e06.get("missing_conditions"):
            lines.append(
                "- Waiting conditions: "
                + ", ".join(f"`{item}`" for item in e06["missing_conditions"])
            )
        lines.append("")
    if e03:
        lines.extend(["## E03 Paired CI", ""])
        for comparison_id, result in e03["comparisons"].items():
            if result["status"] == "COMPLETE":
                point = 100 * float(result["point_delta"])
                lower, upper = (100 * float(value) for value in result["ci95"])
                lines.append(
                    f"- `{comparison_id}`: {point:+.2f} pp "
                    f"[{lower:+.2f}, {upper:+.2f}]"
                )
            else:
                lines.append(
                    f"- `{comparison_id}`: `{result['status']}`"
                )
        lines.append("")
    (output_root / "report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--task",
        choices=("freeze", "e03", "e06", "e07", "all"),
        default="all",
    )
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    registry, canonical = freeze_registry(args.registry, args.out_dir)
    e02_summary_path = (
        args.out_dir
        / "e02_quantity_control"
        / "quantity_control_summary.json"
    )
    e02 = (
        json.loads(e02_summary_path.read_text(encoding="utf-8"))
        if e02_summary_path.exists()
        else None
    )
    e02_status = str((e02 or {}).get("status") or "NOT_RUN")
    e03 = e06 = e07 = None
    if args.task in {"e07", "all"}:
        e07 = run_e07(registry, canonical, args.out_dir)
    if args.task in {"e06", "all"}:
        e06 = run_e06(registry, args.out_dir)
    if args.task in {"e03", "all"}:
        e03 = run_e03(registry, canonical, args.out_dir)
    write_report(
        args.out_dir,
        registry_status="VALID",
        e02=e02,
        e03=e03,
        e06=e06,
        e07=e07,
    )
    overall = {
        "status": (
            "COMPLETE"
            if e03 and e03["status"] == "FROZEN_COMPLETE"
            else "COMPLETE_WITH_PENDING_DEPENDENCIES"
        ),
        "registry": "VALID",
        "e02": e02_status,
        "e03": (e03 or {}).get("status", "NOT_RUN"),
        "e06": (e06 or {}).get("status", "NOT_RUN"),
        "e07": (e07 or {}).get("status", "NOT_RUN"),
    }
    e02_runtime_path = (
        args.out_dir / "e02_quantity_control" / "run_status.json"
    )
    if e02_runtime_path.exists():
        overall["e02_runtime"] = json.loads(
            e02_runtime_path.read_text(encoding="utf-8")
        )
    write_json(args.out_dir / "run_status.json", overall)
    print(json.dumps(overall, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
