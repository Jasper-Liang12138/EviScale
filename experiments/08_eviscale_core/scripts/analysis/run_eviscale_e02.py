#!/usr/bin/env python3
"""Run E02 quantity-controlled Local versus Shared evidence verification."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, is_dataclass
from enum import Enum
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
from eviscale.prompting import (  # noqa: E402
    CCEAPromptMask,
    PromptComposer,
    compact_retry,
)
from eviscale.stages.evidence_adjudication import (  # noqa: E402
    build_answer_bundles,
    clause_verdict_schema,
    parse_clause_verdict,
)
from eviscale.vlm_client import OpenRouterVLM  # noqa: E402

from eviscale_core_experiments import (  # noqa: E402
    BM25Index,
    SOURCES,
    TokenCounter,
    anonymize_evidence,
    append_jsonl,
    candidate_set,
    candidate_slots,
    digest_payload,
    load_registry,
    match_quantity_control,
    normalize_answer,
    read_jsonl,
    select_candidate_answer,
    sha256_file,
    shared_atomic_evidence,
    source_private_evidence,
    stable_digest,
    write_json,
)


DEFAULT_OUTPUT = Path(
    "/work/home/EviScale/artifacts/analysis/"
    "eviscale_core_e02_e03_e06_e07_v1/e02_quantity_control"
)
DEFAULT_ENV = Path("/work/home/pcbcite_vlm/secrets/openrouter.env")
REQUIRED_VERDICT_KEYS = {
    "clause_id",
    "truth",
    "decisive_evidence_ids",
    "opposing_evidence_ids",
    "rejected_evidence",
    "nei_reason",
}


def jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        os.environ.setdefault(key, value.strip().strip("\"'"))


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
    rows = []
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
        rows.append(
            AtomicEvidence(
                evidence_id=str(item.get("evidence_id") or ""),
                text=str(item.get("text") or ""),
                dimension=str(item.get("dimension") or ""),
                evidence_type=evidence_type,
                proposed_by=[],
                metadata=metadata,
            )
        )
    return rows


def source_neutral(text: str) -> str:
    return (
        text.replace("RAW_TRANSFER", "TRANSFER_RELATION")
        .replace("SKILL_APPLICATION", "PROCEDURE_APPLICATION")
    )


def last_by_seed_sample(path: Path) -> dict[tuple[int, str], dict[str, Any]]:
    output = {}
    for row in read_jsonl(path):
        key = (int(row.get("seed") or 0), str(row.get("sample_id") or ""))
        if key[1]:
            output[key] = row
    return output


def successful_call_cache(path: Path) -> dict[str, dict[str, Any]]:
    output = {}
    for row in read_jsonl(path):
        digest = str(row.get("request_digest") or "")
        payload = row.get("payload")
        if digest and isinstance(payload, Mapping) and not row.get("error"):
            output[digest] = dict(payload)
    return output


def build_bm25(
    source_rows: Sequence[Mapping[str, Any]],
) -> BM25Index:
    evidence = []
    for row in source_rows:
        evidence.extend(shared_atomic_evidence(row))
        for source in SOURCES:
            evidence.extend(source_private_evidence(row, source))
    return BM25Index.build(evidence)


def render_prompt(
    evidence: Sequence[Mapping[str, Any]],
    *,
    clause: OptionClause,
    mask: CCEAPromptMask,
    composer: PromptComposer,
) -> tuple[str, str, list[dict[str, Any]]]:
    anonymous, _ = anonymize_evidence(evidence)
    system, prompt = composer.clause_verifier(
        prompt_evidence(anonymous),
        clause,
        mask=mask,
    )
    return source_neutral(system), source_neutral(prompt), anonymous


def model_call(
    client: OpenRouterVLM,
    *,
    model_config: Mapping[str, Any],
    request_context: Mapping[str, Any],
    system: str,
    prompt: str,
    image_paths: Sequence[str],
    response_schema: Mapping[str, Any],
    call_cache: dict[str, dict[str, Any]],
    cache_lock: threading.Lock,
) -> dict[str, Any]:
    request = {
        "model": model_config["model"],
        "temperature": model_config["temperature"],
        "top_p": model_config["top_p"],
        "seed": model_config["seed"],
        "max_tokens": model_config["max_tokens"],
        "retry_max_tokens": model_config["retry_max_tokens"],
        "system": system,
        "prompt": prompt,
        "image_paths": list(image_paths),
        "response_schema": dict(response_schema),
        "required_keys": sorted(REQUIRED_VERDICT_KEYS),
    }
    request_digest = digest_payload(request)
    with cache_lock:
        cached = call_cache.get(request_digest)
    base = {
        **request_context,
        "request_digest": request_digest,
        "request": request,
    }
    if cached is not None:
        return {
            "payload": dict(cached),
            "call_record": {
                **base,
                "payload": dict(cached),
                "cache_hit": True,
                "logical_call_success": True,
            },
        }
    try:
        response = client.generate_json(
            prompt=prompt,
            repair_prompt=compact_retry(prompt),
            system=system,
            image_paths=image_paths,
            max_tokens=int(model_config["max_tokens"]),
            retry_max_tokens=int(model_config["retry_max_tokens"]),
            required_keys=REQUIRED_VERDICT_KEYS,
            response_schema=dict(response_schema),
            temperature=float(model_config["temperature"]),
            top_p=float(model_config["top_p"]),
            seed=int(model_config["seed"]),
        )
    except Exception as error:
        return {
            "error": f"{type(error).__name__}: {error}",
            "call_record": {
                **base,
                "error": f"{type(error).__name__}: {error}",
                "cache_hit": False,
                "logical_call_success": False,
            },
        }
    payload = dict(response.payload)
    with cache_lock:
        call_cache[request_digest] = payload
    return {
        "payload": payload,
        "call_record": {
            **base,
            "payload": payload,
            "raw_response": response.text,
            "finish_reason": response.finish_reason,
            "retried": response.retried,
            "diagnostics": dict(response.diagnostics),
            "cache_hit": False,
            "logical_call_success": True,
        },
    }


def process_sample(
    row: Mapping[str, Any],
    *,
    run_id: str,
    verifier_seed: int,
    model_config: Mapping[str, Any],
    trace_sha256: str,
    config_sha256: str,
    tokenizer: TokenCounter,
    bm25: BM25Index,
    query: Any,
    adapter: Any,
    client: OpenRouterVLM,
    call_cache: dict[str, dict[str, Any]],
    cache_lock: threading.Lock,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], list[str]]:
    sample_id = str(row.get("sample_id") or "")
    semantics, clauses = cached_semantics(row)
    by_clause_id = {
        clause.clause_id: clause
        for values in clauses.values()
        for clause in values
    }
    slots = [slot for slot in candidate_slots(row) if not slot["abstain"]]
    if not slots:
        return None, [], ["no active candidates"]
    active_answers = candidate_set(row)
    mask = CCEAPromptMask.create(query, active_answers, clauses, opaque=True)
    composer = PromptComposer(adapter)
    shared_pool = shared_atomic_evidence(row)
    jobs = []
    match_records = []

    for slot in slots:
        source = str(slot["slot_id"])
        answer = str(slot["answer"])
        local_pool = source_private_evidence(row, source)
        clause_ids = required_clause_ids(answer, clauses)
        if any(clause_id not in by_clause_id for clause_id in clause_ids):
            return None, [], [f"missing Clause for {slot['candidate_id']}"]
        for clause_id in clause_ids:
            clause = by_clause_id[clause_id]

            def count_prompt(
                selected: Sequence[Mapping[str, Any]],
            ) -> int:
                system, prompt, _ = render_prompt(
                    selected,
                    clause=clause,
                    mask=mask,
                    composer=composer,
                )
                return tokenizer.count(f"{system}\n{prompt}")

            matched = match_quantity_control(
                local_pool,
                shared_pool,
                clause_text=clause.text,
                bm25=bm25,
                local_token_count=count_prompt,
                shared_token_count=count_prompt,
            )
            match_record = {
                "candidate_id": slot["candidate_id"],
                "source_slot": source,
                "answer": answer,
                "clause_id": clause_id,
                "q": matched["q"],
                "token_band": matched["token_band"],
                "local_evidence_ids": [
                    item.get("evidence_id")
                    for item in matched["local"]["evidence"]
                ],
                "shared_evidence_ids": [
                    item.get("evidence_id")
                    for item in matched["shared"]["evidence"]
                ],
                "local_input_tokens": matched["local"]["tokens"],
                "shared_input_tokens": matched["shared"]["tokens"],
                "token_difference": matched["token_difference"],
                "local_bm25_score": matched["local"]["score"],
                "shared_bm25_score": matched["shared"]["score"],
                "match_digest": matched["digest"],
                "no_evidence_reason": matched.get("no_evidence_reason"),
            }
            match_records.append(match_record)
            for arm in ("local", "shared"):
                selected = matched[arm]["evidence"]
                system, prompt, anonymous = render_prompt(
                    selected,
                    clause=clause,
                    mask=mask,
                    composer=composer,
                )
                jobs.append(
                    {
                        "arm": arm,
                        "slot": slot,
                        "clause": clause,
                        "system": system,
                        "prompt": prompt,
                        "evidence": anonymous,
                        "q": matched["q"],
                        "token_band": matched["token_band"],
                        "input_tokens": tokenizer.count(
                            f"{system}\n{prompt}"
                        ),
                        "match_digest": matched["digest"],
                    }
                )

    def verify(job: Mapping[str, Any]) -> dict[str, Any]:
        arm = str(job["arm"])
        slot = job["slot"]
        clause = job["clause"]
        evidence = job["evidence"]
        opaque_clause_id = mask.encode_clause(clause.clause_id)
        request_context = {
            "sample_id": sample_id,
            "model_id": model_config["model"],
            "seed": verifier_seed,
            "condition": f"quantity_controlled_{arm}",
            "run_id": run_id,
            "candidate_id": slot["candidate_id"],
            "source_slot": slot["slot_id"],
            "clause_id": clause.clause_id,
            "gold_answer": normalize_answer(row.get("gold_answer")),
            "evidence_item_count": len(evidence),
            "input_tokens": job["input_tokens"],
            "output_tokens": None,
            "token_basis": "tokenizer_estimated",
            "tokenizer_revision": tokenizer.revision,
            "token_band": job["token_band"],
            "q": job["q"],
            "match_digest": job["match_digest"],
            "input_trace_sha256": trace_sha256,
            "input_config_sha256": config_sha256,
        }
        if int(job["q"]) == 0:
            payload = {
                "clause_id": opaque_clause_id,
                "truth": "NEI",
                "decisive_evidence_ids": [],
                "opposing_evidence_ids": [],
                "rejected_evidence": [],
                "nei_reason": "NO_RELEVANT_EVIDENCE",
            }
            return {
                "job": job,
                "payload": payload,
                "call_record": {
                    **request_context,
                    "payload": payload,
                    "request_digest": digest_payload(
                        {
                            "q": 0,
                            "sample_id": sample_id,
                            "candidate_id": slot["candidate_id"],
                            "clause_id": clause.clause_id,
                            "arm": arm,
                            "seed": verifier_seed,
                        }
                    ),
                    "logical_call_success": True,
                    "call_executed": False,
                    "no_evidence_reason": "NO_EVIDENCE_MATCH",
                },
            }
        outcome = model_call(
            client,
            model_config=model_config,
            request_context=request_context,
            system=str(job["system"]),
            prompt=str(job["prompt"]),
            image_paths=tuple(asset.uri for asset in query.media_assets),
            response_schema=clause_verdict_schema(
                opaque_clause_id,
                [str(item["evidence_id"]) for item in evidence],
            ),
            call_cache=call_cache,
            cache_lock=cache_lock,
        )
        outcome["job"] = job
        return outcome

    completed = []
    with ThreadPoolExecutor(
        max_workers=int(model_config["max_inflight"])
    ) as executor:
        futures = [executor.submit(verify, job) for job in jobs]
        for future in futures:
            completed.append(future.result())
    completed.sort(
        key=lambda item: (
            item["job"]["arm"],
            item["job"]["slot"]["candidate_id"],
            item["job"]["clause"].clause_id,
        )
    )
    errors = [
        str(item["error"]) for item in completed if item.get("error")
    ]
    call_records = [dict(item["call_record"]) for item in completed]
    if errors:
        return None, call_records, errors

    verdicts: dict[str, dict[str, dict[str, Any]]] = {
        arm: {str(slot["candidate_id"]): {} for slot in slots}
        for arm in ("local", "shared")
    }
    evidence_by_job: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for item in completed:
        job = item["job"]
        decoded = mask.decode_clause_verdict(item["payload"])
        candidate_id = str(job["slot"]["candidate_id"])
        clause_id = str(job["clause"].clause_id)
        arm = str(job["arm"])
        valid_ids = {
            str(evidence["evidence_id"]) for evidence in job["evidence"]
        }
        verdict = parse_clause_verdict(
            decoded,
            clause_id=clause_id,
            evidence_ids=valid_ids,
        )
        verdicts[arm][candidate_id][clause_id] = verdict
        evidence_by_job[(arm, candidate_id, clause_id)] = job["evidence"]

    arm_results = {}
    for arm in ("local", "shared"):
        candidate_records = []
        for slot in slots:
            candidate_id = str(slot["candidate_id"])
            answer = str(slot["answer"])
            candidate_verdicts = verdicts[arm][candidate_id]
            if answer == "E":
                bundle = adapter.semantics_policy.evaluate_special_candidates(
                    query,
                    {answer},
                    clauses,
                    candidate_verdicts,
                    semantics,
                )[answer]
            else:
                bundle = build_answer_bundles(
                    {answer},
                    clauses,
                    candidate_verdicts,
                    semantics=semantics,
                )[answer]
            candidate_records.append(
                {
                    "candidate_id": candidate_id,
                    "source_slot": slot["slot_id"],
                    "answer": answer,
                    "status": bundle.status.value,
                    "bundle": jsonable(bundle),
                    "clause_verdicts": jsonable(candidate_verdicts),
                    "clause_evidence": {
                        clause_id: evidence_by_job[
                            (arm, candidate_id, clause_id)
                        ]
                        for clause_id in candidate_verdicts
                    },
                }
            )
        decision = select_candidate_answer(sample_id, candidate_records)
        gold = normalize_answer(row.get("gold_answer"))
        coverage = float(gold in active_answers)
        accuracy = float(decision["final_answer"] == gold)
        arm_results[arm] = {
            "candidate_records": candidate_records,
            "decision": decision,
            "final_answer": decision["final_answer"],
            "coverage": coverage,
            "accuracy": accuracy,
            "selection_regret": coverage - accuracy,
        }
        for call in call_records:
            if call["condition"] == f"quantity_controlled_{arm}":
                call["final_answer"] = decision["final_answer"]
                output_text = json.dumps(
                    call.get("payload") or {},
                    ensure_ascii=False,
                )
                call["output_tokens"] = tokenizer.count(output_text)

    return (
        {
            "sample_id": sample_id,
            "model_id": model_config["model"],
            "seed": verifier_seed,
            "condition": "quantity_controlled_local_shared",
            "run_id": run_id,
            "candidate_id": [slot["candidate_id"] for slot in slots],
            "candidate_slots": slots,
            "candidate_set": sorted(active_answers),
            "candidate_conflict": len(active_answers) > 1,
            "final_answer": {
                "local": arm_results["local"]["final_answer"],
                "shared": arm_results["shared"]["final_answer"],
            },
            "gold_answer": normalize_answer(row.get("gold_answer")),
            "local": arm_results["local"],
            "shared": arm_results["shared"],
            "quantity_matches": match_records,
            "input_trace_sha256": trace_sha256,
            "input_config_sha256": config_sha256,
            "bm25_corpus_sha256": bm25.corpus_sha256,
            "tokenizer_revision": tokenizer.revision,
        },
        call_records,
        [],
    )


def summarize_records(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    by_seed: dict[int, list[Mapping[str, Any]]] = {}
    for row in records:
        by_seed.setdefault(int(row["seed"]), []).append(row)
    seed_summaries = {}
    for seed, rows in sorted(by_seed.items()):
        summary = {}
        for arm in ("local", "shared"):
            conflict_rows = [
                row for row in rows if row.get("candidate_conflict")
            ]
            covered_conflicts = [
                row
                for row in conflict_rows
                if float((row.get(arm) or {}).get("coverage") or 0.0) == 1.0
            ]
            summary[arm] = {
                "sample_count": len(rows),
                "coverage": statistics.fmean(
                    float(row[arm]["coverage"]) for row in rows
                ),
                "accuracy": statistics.fmean(
                    float(row[arm]["accuracy"]) for row in rows
                ),
                "selection_regret": statistics.fmean(
                    float(row[arm]["selection_regret"]) for row in rows
                ),
                "conflict_resolution_accuracy": (
                    statistics.fmean(
                        float(row[arm]["accuracy"]) for row in conflict_rows
                    )
                    if conflict_rows
                    else None
                ),
                "covered_conflict_resolution_accuracy": (
                    statistics.fmean(
                        float(row[arm]["accuracy"])
                        for row in covered_conflicts
                    )
                    if covered_conflicts
                    else None
                ),
            }
        summary["shared_minus_local_regret"] = (
            summary["shared"]["selection_regret"]
            - summary["local"]["selection_regret"]
        )
        seed_summaries[str(seed)] = summary
    all_matches = [
        match
        for row in records
        for match in row.get("quantity_matches", [])
    ]
    return {
        "status": "COMPLETE",
        "record_count": len(records),
        "seed_count": len(by_seed),
        "by_seed": seed_summaries,
        "matching": {
            "pair_count": len(all_matches),
            "q_zero_count": sum(int(item["q"]) == 0 for item in all_matches),
            "item_count_equal": all(
                len(item["local_evidence_ids"])
                == len(item["shared_evidence_ids"])
                == int(item["q"])
                for item in all_matches
            ),
            "same_token_band": all(
                int(item["local_input_tokens"]) // 64
                == int(item["shared_input_tokens"]) // 64
                == int(item["token_band"])
                for item in all_matches
            ),
            "mean_token_difference": (
                statistics.fmean(
                    int(item["token_difference"]) for item in all_matches
                )
                if all_matches
                else None
            ),
        },
    }


def write_status(
    path: Path,
    *,
    status: str,
    expected: int,
    completed: int,
    failed: int,
    client: OpenRouterVLM | None,
) -> None:
    write_json(
        path,
        {
            "status": status,
            "expected": expected,
            "completed": completed,
            "failed": failed,
            "llm_calls": client.call_stats() if client else {},
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--seed", action="append", type=int, default=[])
    parser.add_argument("--dependency-index", type=int, default=0)
    args = parser.parse_args(argv)

    registry = load_registry(args.registry)
    dependencies = (registry.get("dependencies") or {}).get(
        "evidence_sharing", []
    )
    if args.dependency_index >= len(dependencies):
        parser.error("evidence-sharing dependency index is out of range")
    dependency = dependencies[args.dependency_index]
    trace_path = Path(dependency["trace_path"])
    trace_sha256 = sha256_file(trace_path)
    if trace_sha256 != str(dependency["trace_sha256"]):
        parser.error("E02 source trace SHA256 mismatch")
    source_rows = read_jsonl(trace_path)
    if len(source_rows) != 100 or len(
        {str(row.get("sample_id") or "") for row in source_rows}
    ) != 100:
        parser.error("E02 requires exactly 100 unique source samples")
    selected = set(args.sample_id)
    if selected:
        source_rows = [
            row
            for row in source_rows
            if str(row.get("sample_id") or "") in selected
        ]
        found = {str(row.get("sample_id") or "") for row in source_rows}
        if found != selected:
            parser.error(f"unknown sample IDs: {sorted(selected - found)}")

    adapter = create_adapter("pcb_bench.task2")
    problems = adapter.dataset_codec.load(Path(dependency["manifest_path"]))
    problem_by_id = {problem.sample_id: problem for problem in problems}
    missing = [
        str(row.get("sample_id") or "")
        for row in source_rows
        if str(row.get("sample_id") or "") not in problem_by_id
    ]
    if missing:
        parser.error(f"manifest is missing E02 samples: {missing[:5]}")

    tokenizer = TokenCounter(str(dependency["tokenizer_revision"]))
    bm25 = build_bm25(source_rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "bm25_index.json", bm25.to_dict())
    write_json(
        args.out_dir / "frozen_input_manifest.json",
        {
            "trace_path": str(trace_path),
            "trace_sha256": trace_sha256,
            "manifest_path": dependency["manifest_path"],
            "manifest_sha256": sha256_file(Path(dependency["manifest_path"])),
            "config_sha256": dependency["config_sha256"],
            "tokenizer_revision": tokenizer.revision,
            "bm25": bm25.to_dict(),
            "sample_count": len(source_rows),
        },
    )
    records_path = args.out_dir / "quantity_control_records.jsonl"
    calls_path = args.out_dir / "verifier_calls.jsonl"
    failures_path = args.out_dir / "failures.jsonl"
    status_path = args.out_dir / "run_status.json"
    for artifact_path in (records_path, calls_path, failures_path):
        artifact_path.touch(exist_ok=True)
    existing_all = last_by_seed_sample(records_path)
    call_cache = successful_call_cache(calls_path)
    cache_lock = threading.Lock()
    load_env(args.env_file)

    seed_runs = [
        item
        for item in dependency.get("seed_runs", [])
        if not args.seed or int(item["verifier_seed"]) in set(args.seed)
    ]
    if not seed_runs:
        parser.error("no E02 verifier seeds selected")
    selected_seeds = {int(item["verifier_seed"]) for item in seed_runs}
    selected_samples = {
        str(row.get("sample_id") or "") for row in source_rows
    }
    existing = {
        key: value
        for key, value in existing_all.items()
        if key[0] in selected_seeds and key[1] in selected_samples
    }
    expected = len(source_rows) * len(seed_runs)
    failures: dict[tuple[int, str], list[str]] = {}
    client: OpenRouterVLM | None = None

    for seed_run in seed_runs:
        verifier_seed = int(seed_run["verifier_seed"])
        verifier = dict(dependency["verifier"])
        verifier["seed"] = verifier_seed
        run_id = str(
            seed_run.get("e02_run_id")
            or f"e02_qc_{dependency['run_id']}_vseed{verifier_seed}"
        )
        if client is None:
            client = OpenRouterVLM(
                model=str(verifier["model"]),
                image_root=Path(dependency["image_root"]),
                max_inflight=int(verifier["max_inflight"]),
            )
        for pass_index in (1, 2):
            for index, row in enumerate(source_rows, 1):
                sample_id = str(row.get("sample_id") or "")
                key = (verifier_seed, sample_id)
                if key in existing:
                    continue
                if pass_index == 2 and key not in failures:
                    continue
                print(
                    f"[seed {verifier_seed} pass {pass_index}] "
                    f"{index}/{len(source_rows)} {sample_id}",
                    flush=True,
                )
                result, calls, errors = process_sample(
                    row,
                    run_id=run_id,
                    verifier_seed=verifier_seed,
                    model_config=verifier,
                    trace_sha256=trace_sha256,
                    config_sha256=str(
                        seed_run.get("config_sha256")
                        or dependency["config_sha256"]
                    ),
                    tokenizer=tokenizer,
                    bm25=bm25,
                    query=problem_by_id[sample_id].to_inference_input(),
                    adapter=adapter,
                    client=client,
                    call_cache=call_cache,
                    cache_lock=cache_lock,
                )
                for call in calls:
                    append_jsonl(
                        calls_path,
                        {**call, "pass_index": pass_index},
                    )
                if result is not None:
                    append_jsonl(records_path, result)
                    existing[key] = result
                    failures.pop(key, None)
                else:
                    failures[key] = errors
                    append_jsonl(
                        failures_path,
                        {
                            "sample_id": sample_id,
                            "model_id": verifier["model"],
                            "seed": verifier_seed,
                            "condition": "quantity_controlled_local_shared",
                            "run_id": run_id,
                            "candidate_id": [
                                slot["candidate_id"]
                                for slot in candidate_slots(row)
                                if not slot["abstain"]
                            ],
                            "final_answer": None,
                            "gold_answer": normalize_answer(
                                row.get("gold_answer")
                            ),
                            "input_trace_sha256": trace_sha256,
                            "input_config_sha256": (
                                seed_run.get("config_sha256")
                                or dependency["config_sha256"]
                            ),
                            "pass_index": pass_index,
                            "errors": errors,
                        },
                    )
                write_status(
                    status_path,
                    status="RUNNING",
                    expected=expected,
                    completed=len(existing),
                    failed=len(failures),
                    client=client,
                )

    if len(existing) != expected or failures:
        write_status(
            status_path,
            status="FAILED",
            expected=expected,
            completed=len(existing),
            failed=len(failures),
            client=client,
        )
        return 1
    records = [
        existing[key]
        for key in sorted(existing)
        if key[0] in selected_seeds and key[1] in selected_samples
    ]
    summary = summarize_records(records)
    write_json(args.out_dir / "quantity_control_summary.json", summary)
    write_status(
        status_path,
        status="COMPLETE",
        expected=expected,
        completed=len(existing),
        failed=0,
        client=client,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
