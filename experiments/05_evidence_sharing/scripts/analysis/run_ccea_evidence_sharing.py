#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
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

from eviscale.adapters.registry import create_adapter
from eviscale.contracts import (
    ClauseLogic,
    OptionClause,
    QueryPolarity,
    QuestionSemantics,
)
from eviscale.prompting import CCEAPromptMask, PromptComposer, compact_retry
from eviscale.stages.evidence_adjudication import (
    build_answer_bundles,
    clause_verdict_schema,
    parse_clause_verdict,
)
from eviscale.vlm_client import OpenRouterVLM

from ccea_evidence_sharing import (
    MODEL_CONFIG,
    SOURCES,
    anonymous_candidates,
    answer_only_prompt,
    candidate_answers,
    candidate_set,
    private_evidence,
    prompt_evidence,
    required_clause_ids,
    select_private_answer,
    source_neutral_verifier_text,
    shared_result_row,
    validate_voter_answer,
    vote_diagnostics,
    voter_schema,
)


DEFAULT_TRACE = Path(
    "/work/home/EviScale/artifacts/staging/"
    "task2_eviscale_core_v6_eval100_704cc11/trace.jsonl"
)
DEFAULT_MANIFEST = Path(
    "/work/home/EviScale/data/manifests/task2_seed13_170_50_50.jsonl"
)
DEFAULT_IMAGE_ROOT = Path(
    "/work/home/EviScale/data/Task2-Image-Text-QA_and_CQ_evaluation"
)
DEFAULT_OUTPUT = Path(
    "/work/home/EviScale/artifacts/analysis/"
    "ccea_evidence_sharing_704cc11"
)
DEFAULT_ENV = Path("/work/home/pcbcite_vlm/secrets/openrouter.env")
LOCKED_TRACE_SHA256 = (
    "9d2c00f2c7fac80e4ca2ddcc9ded05f10144a57bc39db74a755654f604cafeb0"
)
LOCKED_MANIFEST_SHA256 = (
    "78d1e1d3435bdc3a58b771c84b9138bda00b2fd8e686f0afc6bf9041d6efe5dc"
)
_JSONL_WRITE_LOCK = threading.Lock()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError(f"JSONL row is not an object: {path}")
        rows.append(payload)
    return rows


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (
        json.dumps(_jsonable(payload), ensure_ascii=False) + "\n"
    ).encode("utf-8")
    with _JSONL_WRITE_LOCK:
        descriptor = os.open(
            path,
            os.O_APPEND | os.O_CREAT | os.O_WRONLY,
            0o644,
        )
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(descriptor, view):]
        finally:
            os.close(descriptor)


def _last_by_sample(path: Path) -> dict[str, dict[str, Any]]:
    output = {}
    for row in _read_jsonl(path):
        sample_id = str(row.get("sample_id") or "")
        if sample_id:
            output[sample_id] = row
    return output


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest_payload(payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_env(path: Path) -> None:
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


def _cached_semantics(
    row: Mapping[str, Any],
) -> tuple[QuestionSemantics, dict[str, list[OptionClause]]]:
    adjudication = row.get("adjudication") or {}
    spec = adjudication.get("semantic_spec") or {}
    question = spec.get("question") or {}
    semantics = QuestionSemantics(
        QueryPolarity(str(question.get("polarity") or "SELECT_TRUE")),
        str(question.get("polarity_rule") or "cached_trace"),
    )
    raw_clauses = spec.get("clauses") or adjudication.get("clauses") or {}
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


def _validate_source_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    sample_ids = [str(row.get("sample_id") or "") for row in rows]
    if any(not sample_id for sample_id in sample_ids):
        raise ValueError("source trace contains an empty sample_id")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("source trace contains duplicate sample_ids")
    for row in rows:
        sample_id = str(row.get("sample_id") or "")
        hypotheses = row.get("hypotheses") or {}
        if set(hypotheses) != set(SOURCES):
            raise ValueError(
                f"{sample_id} does not contain exactly the three frozen sources"
            )
        if not candidate_set(row):
            raise ValueError(f"{sample_id} has no frozen candidate")
        adjudication = row.get("adjudication") or {}
        if not adjudication.get("evidence_proposals"):
            raise ValueError(f"{sample_id} has no Evidence Proposal")
        if not adjudication.get("atomic_evidence"):
            raise ValueError(f"{sample_id} has no Atomic Evidence")
        if not (adjudication.get("semantic_spec") or {}).get("clauses"):
            raise ValueError(f"{sample_id} has no cached Clause semantics")


def _successful_call_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache = {}
    for row in _read_jsonl(path):
        digest = str(row.get("request_digest") or "")
        payload = row.get("payload")
        if digest and isinstance(payload, dict) and not row.get("error"):
            cache[digest] = dict(payload)
    return cache


def _model_call(
    client: OpenRouterVLM,
    *,
    sample_id: str,
    condition: str,
    stage: str,
    system: str,
    prompt: str,
    image_paths: Sequence[str],
    response_schema: Mapping[str, Any],
    required_keys: set[str],
    call_cache: dict[str, dict[str, Any]],
    cache_lock: threading.Lock,
    source: str | None = None,
    clause_id: str | None = None,
) -> dict[str, Any]:
    request = {
        "model": MODEL_CONFIG["model"],
        "temperature": MODEL_CONFIG["temperature"],
        "top_p": MODEL_CONFIG["top_p"],
        "seed": MODEL_CONFIG["seed"],
        "max_tokens": MODEL_CONFIG["max_tokens"],
        "retry_max_tokens": MODEL_CONFIG["retry_max_tokens"],
        "system": system,
        "prompt": prompt,
        "image_paths": list(image_paths),
        "response_schema": dict(response_schema),
        "required_keys": sorted(required_keys),
    }
    request_digest = _digest_payload(request)
    with cache_lock:
        cached = call_cache.get(request_digest)
    base_record = {
        "sample_id": sample_id,
        "condition": condition,
        "stage": stage,
        "source": source,
        "clause_id": clause_id,
        "request_digest": request_digest,
        "request": request,
    }
    if cached is not None:
        return {
            "payload": dict(cached),
            "call_record": {
                **base_record,
                "payload": dict(cached),
                "cache_hit": True,
            },
        }
    try:
        response = client.generate_json(
            prompt=prompt,
            repair_prompt=compact_retry(prompt),
            system=system,
            image_paths=image_paths,
            max_tokens=MODEL_CONFIG["max_tokens"],
            retry_max_tokens=MODEL_CONFIG["retry_max_tokens"],
            required_keys=required_keys,
            response_schema=dict(response_schema),
            temperature=MODEL_CONFIG["temperature"],
            top_p=MODEL_CONFIG["top_p"],
            seed=MODEL_CONFIG["seed"],
        )
    except Exception as error:
        return {
            "error": f"{type(error).__name__}: {error}",
            "call_record": {
                **base_record,
                "error": f"{type(error).__name__}: {error}",
                "cache_hit": False,
            },
        }
    payload = dict(response.payload)
    with cache_lock:
        call_cache[request_digest] = payload
    return {
        "payload": payload,
        "call_record": {
            **base_record,
            "payload": payload,
            "raw_response": response.text,
            "finish_reason": response.finish_reason,
            "retried": response.retried,
            "diagnostics": dict(response.diagnostics),
            "cache_hit": False,
        },
    }


def _answer_only(
    row: Mapping[str, Any],
    client: OpenRouterVLM,
    call_cache: dict[str, dict[str, Any]],
    cache_lock: threading.Lock,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], str | None]:
    sample_id = str(row.get("sample_id") or "")
    candidates = anonymous_candidates(row)
    if not candidates:
        return None, [], "no active candidates"
    system, prompt = answer_only_prompt(candidates)
    outcome = _model_call(
        client,
        sample_id=sample_id,
        condition="answer_only",
        stage="plurality_voter",
        system=system,
        prompt=prompt,
        image_paths=(),
        response_schema=voter_schema(candidates),
        required_keys={"answer"},
        call_cache=call_cache,
        cache_lock=cache_lock,
    )
    call_records = [outcome["call_record"]]
    if outcome.get("error"):
        return None, call_records, str(outcome["error"])
    try:
        answer = validate_voter_answer(outcome["payload"], candidates)
    except Exception as error:
        return None, call_records, f"{type(error).__name__}: {error}"
    diagnostics = vote_diagnostics(candidates, answer)
    return {
        "sample_id": sample_id,
        "condition": "answer_only",
        "candidates": candidates,
        "candidate_set": sorted({item["answer"] for item in candidates}),
        "candidate_disagreement": diagnostics["candidate_disagreement"],
        "final_answer": answer,
        "decision": {
            "status": "VLM_PLURALITY_VOTE",
            "final_answer": answer,
            "forced_choice_used": diagnostics["no_majority"],
            "diagnostics": diagnostics,
        },
    }, call_records, None


def _private_evidence_condition(
    row: Mapping[str, Any],
    query: Any,
    adapter: Any,
    client: OpenRouterVLM,
    call_cache: dict[str, dict[str, Any]],
    cache_lock: threading.Lock,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], str | None]:
    sample_id = str(row.get("sample_id") or "")
    semantics, clauses = _cached_semantics(row)
    answers = candidate_answers(row)
    active = {source: answer for source, answer in answers.items() if answer}
    if not active:
        return None, [], "no active candidates"
    mask = CCEAPromptMask.create(query, candidate_set(row), clauses, opaque=True)
    composer = PromptComposer(adapter)
    jobs = []
    source_context = {}
    for source in SOURCES:
        answer = active.get(source)
        if not answer:
            continue
        evidence, diagnostics = private_evidence(row, source)
        typed_evidence = prompt_evidence(evidence)
        by_id = {
            clause.clause_id: clause
            for values in clauses.values()
            for clause in values
        }
        clause_ids = required_clause_ids(answer, clauses)
        missing = [clause_id for clause_id in clause_ids if clause_id not in by_id]
        if missing:
            return None, [], f"missing cached clauses for {source}: {missing}"
        source_context[source] = {
            "answer": answer,
            "evidence": evidence,
            "diagnostics": diagnostics,
            "typed_evidence": typed_evidence,
            "clauses": [by_id[clause_id] for clause_id in clause_ids],
        }
        for clause in source_context[source]["clauses"]:
            system, prompt = composer.clause_verifier(
                typed_evidence, clause, mask=mask
            )
            system = source_neutral_verifier_text(system)
            prompt = source_neutral_verifier_text(prompt)
            opaque_clause_id = mask.encode_clause(clause.clause_id)
            jobs.append(
                (
                    source,
                    clause,
                    system,
                    prompt,
                    clause_verdict_schema(
                        opaque_clause_id,
                        [item.evidence_id for item in typed_evidence],
                    ),
                )
            )

    def verify(job: tuple[Any, ...]) -> tuple[str, OptionClause, dict[str, Any]]:
        source, clause, system, prompt, schema = job
        outcome = _model_call(
            client,
            sample_id=sample_id,
            condition="private_evidence",
            stage="independent_clause_verifier",
            source=source,
            clause_id=clause.clause_id,
            system=system,
            prompt=prompt,
            image_paths=tuple(asset.uri for asset in query.media_assets),
            response_schema=schema,
            required_keys={
                "clause_id",
                "truth",
                "decisive_evidence_ids",
                "opposing_evidence_ids",
                "rejected_evidence",
                "nei_reason",
            },
            call_cache=call_cache,
            cache_lock=cache_lock,
        )
        return source, clause, outcome

    completed = []
    with ThreadPoolExecutor(max_workers=MODEL_CONFIG["max_inflight"]) as executor:
        futures = [executor.submit(verify, job) for job in jobs]
        for future in futures:
            completed.append(future.result())
    completed.sort(key=lambda item: (SOURCES.index(item[0]), item[1].clause_id))
    call_records = [item[2]["call_record"] for item in completed]
    errors = [
        f"{source}/{clause.clause_id}: {outcome['error']}"
        for source, clause, outcome in completed
        if outcome.get("error")
    ]
    if errors:
        return None, call_records, "; ".join(errors)

    verdicts_by_source: dict[str, dict[str, Any]] = {
        source: {} for source in active
    }
    for source, clause, outcome in completed:
        decoded = mask.decode_clause_verdict(outcome["payload"])
        valid_ids = {
            item["evidence_id"] for item in source_context[source]["evidence"]
        }
        verdicts_by_source[source][clause.clause_id] = parse_clause_verdict(
            decoded,
            clause_id=clause.clause_id,
            evidence_ids=valid_ids,
        )

    source_records = []
    for source in SOURCES:
        if source not in active:
            continue
        answer = active[source]
        verdicts = verdicts_by_source[source]
        if answer == "E":
            bundle = adapter.semantics_policy.evaluate_special_candidates(
                query,
                {answer},
                clauses,
                verdicts,
                semantics,
            )[answer]
        else:
            bundle = build_answer_bundles(
                {answer}, clauses, verdicts, semantics=semantics
            )[answer]
        source_records.append(
            {
                "source": source,
                "answer": answer,
                "status": bundle.status.value,
                "bundle": _jsonable(bundle),
                "clause_verdicts": _jsonable(verdicts),
                "private_evidence": source_context[source]["evidence"],
                "evidence_diagnostics": source_context[source]["diagnostics"],
            }
        )
    selection = select_private_answer(sample_id, source_records)
    schema_downgrades = sum(
        verdict.nei_reason == "SCHEMA_DOWNGRADE"
        for verdicts in verdicts_by_source.values()
        for verdict in verdicts.values()
    )
    return {
        "sample_id": sample_id,
        "condition": "private_evidence",
        "candidate_answers": answers,
        "candidate_set": sorted(candidate_set(row)),
        "candidate_disagreement": len(candidate_set(row)) > 1,
        "source_records": source_records,
        "final_answer": selection["final_answer"],
        "decision": {
            "status": "PRIVATE_EVIDENCE_ARBITRATION",
            **selection,
            "schema_downgrades": schema_downgrades,
        },
    }, call_records, None


def _write_status(
    path: Path,
    *,
    status: str,
    total: int,
    answer_count: int,
    private_count: int,
    shared_count: int,
    failures: Mapping[str, Mapping[str, str]],
    client: OpenRouterVLM | None,
) -> None:
    payload = {
        "status": status,
        "total": total,
        "conditions": {
            "answer_only": answer_count,
            "private_evidence": private_count,
            "shared_atomic_evidence": shared_count,
        },
        "failures": dict(failures),
        "llm_calls": client.call_stats() if client is not None else {},
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the CCEA Answer-only, Private, and Shared evidence ablation."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--trace-in", type=Path, default=DEFAULT_TRACE)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--seed", type=int, default=MODEL_CONFIG["seed"])
    parser.add_argument(
        "--expected-trace-sha256", default=LOCKED_TRACE_SHA256
    )
    parser.add_argument(
        "--condition",
        choices=("all", "answer_only", "private_evidence"),
        default="all",
    )
    args = parser.parse_args(argv)
    MODEL_CONFIG["seed"] = args.seed

    trace_sha256 = _sha256_file(args.trace_in)
    if args.expected_trace_sha256 and trace_sha256 != args.expected_trace_sha256:
        parser.error("source trace SHA256 does not match")
    source_rows = _read_jsonl(args.trace_in)
    if len(source_rows) != 100:
        parser.error(f"source trace must contain 100 rows, got {len(source_rows)}")
    try:
        _validate_source_rows(source_rows)
    except ValueError as error:
        parser.error(str(error))
    manifest_sha256 = _sha256_file(args.manifest)
    if manifest_sha256 != LOCKED_MANIFEST_SHA256:
        parser.error("manifest SHA256 does not match the frozen 76% experiment")
    selected = set(args.sample_id)
    if selected:
        source_rows = [
            row for row in source_rows
            if str(row.get("sample_id") or "") in selected
        ]
        found = {str(row.get("sample_id") or "") for row in source_rows}
        if found != selected:
            parser.error(f"missing selected sample ids: {sorted(selected - found)}")

    adapter = create_adapter("pcb_bench.task2")
    problems = adapter.dataset_codec.load(args.manifest)
    problem_by_id = {problem.sample_id: problem for problem in problems}
    missing_problem_ids = [
        str(row.get("sample_id") or "")
        for row in source_rows
        if str(row.get("sample_id") or "") not in problem_by_id
    ]
    if missing_problem_ids:
        parser.error(f"trace samples absent from manifest: {missing_problem_ids}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    conditions_dir = args.out_dir / "conditions"
    conditions_dir.mkdir(parents=True, exist_ok=True)
    answer_path = conditions_dir / "answer_only.jsonl"
    private_path = conditions_dir / "private_evidence.jsonl"
    shared_path = conditions_dir / "shared_atomic_evidence.jsonl"
    calls_path = args.out_dir / "model_calls.jsonl"
    status_path = args.out_dir / "run_status.json"

    frozen = {
        "source_trace": str(args.trace_in),
        "source_trace_sha256": trace_sha256,
        "manifest": str(args.manifest),
        "manifest_sha256": manifest_sha256,
        "image_root": str(args.image_root),
        "sample_count": len(source_rows),
        "model_config": MODEL_CONFIG,
        "samples": [
            {
                "sample_id": str(row.get("sample_id") or ""),
                "candidate_answers": candidate_answers(row),
                "evidence_bundle_digests": {
                    source: str(
                        (((row.get("hypotheses") or {}).get(source) or {}).get(
                            "evidence_bundle"
                        ) or {}).get("digest") or ""
                    )
                    for source in SOURCES
                },
            }
            for row in source_rows
        ],
    }
    frozen_path = args.out_dir / "frozen_input_manifest.json"
    if frozen_path.exists():
        existing = json.loads(frozen_path.read_text(encoding="utf-8"))
        if existing != frozen:
            parser.error("existing frozen input manifest does not match this run")
    else:
        frozen_path.write_text(
            json.dumps(frozen, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    shared_rows = _last_by_sample(shared_path)
    need_answer = args.condition in {"all", "answer_only"}
    need_private = args.condition in {"all", "private_evidence"}
    answer_rows = _last_by_sample(answer_path)
    private_rows = _last_by_sample(private_path)
    failures: dict[str, dict[str, str]] = {}
    _load_env(args.env_file)
    client = OpenRouterVLM(
        model=MODEL_CONFIG["model"],
        image_root=args.image_root,
        max_inflight=MODEL_CONFIG["max_inflight"],
    )
    call_cache = _successful_call_cache(calls_path)
    cache_lock = threading.Lock()

    def process(
        row: Mapping[str, Any],
        pass_index: int,
        condition_executor: ThreadPoolExecutor,
    ) -> None:
        sample_id = str(row.get("sample_id") or "")
        problem = problem_by_id[sample_id]
        query = problem.to_inference_input()
        current_errors = {}
        futures = {}
        if need_answer and sample_id not in answer_rows:
            futures["answer_only"] = condition_executor.submit(
                _answer_only,
                row,
                client,
                call_cache,
                cache_lock,
            )
        if need_private and sample_id not in private_rows:
            futures["private_evidence"] = condition_executor.submit(
                _private_evidence_condition,
                row,
                query,
                adapter,
                client,
                call_cache,
                cache_lock,
            )
        if sample_id not in shared_rows:
            futures["shared_atomic_evidence"] = condition_executor.submit(
                shared_result_row,
                row,
            )

        if "answer_only" in futures:
            try:
                result, calls, error = futures["answer_only"].result()
            except Exception as failure:
                result, calls = None, []
                error = f"{type(failure).__name__}: {failure}"
            for call in calls:
                _append_jsonl(calls_path, {**call, "pass_index": pass_index})
            if result is not None:
                _append_jsonl(answer_path, result)
                answer_rows[sample_id] = result
            if error:
                current_errors["answer_only"] = error
        if "private_evidence" in futures:
            try:
                result, calls, error = futures["private_evidence"].result()
            except Exception as failure:
                result, calls = None, []
                error = f"{type(failure).__name__}: {failure}"
            for call in calls:
                _append_jsonl(calls_path, {**call, "pass_index": pass_index})
            if result is not None:
                _append_jsonl(private_path, result)
                private_rows[sample_id] = result
            if error:
                current_errors["private_evidence"] = error
        if "shared_atomic_evidence" in futures:
            try:
                result = futures["shared_atomic_evidence"].result()
            except Exception as failure:
                result = None
                current_errors["shared_atomic_evidence"] = (
                    f"{type(failure).__name__}: {failure}"
                )
            if result is not None:
                _append_jsonl(shared_path, result)
                shared_rows[sample_id] = result
        if current_errors:
            failures[sample_id] = current_errors
        else:
            failures.pop(sample_id, None)
        _write_status(
            status_path,
            status="RUNNING",
            total=len(source_rows),
            answer_count=len(answer_rows),
            private_count=len(private_rows),
            shared_count=len(shared_rows),
            failures=failures,
            client=client,
        )

    _write_status(
        status_path,
        status="RUNNING",
        total=len(source_rows),
        answer_count=len(answer_rows),
        private_count=len(private_rows),
        shared_count=len(shared_rows),
        failures=failures,
        client=client,
    )
    with ThreadPoolExecutor(max_workers=3) as condition_executor:
        for index, row in enumerate(source_rows, 1):
            sample_id = str(row.get("sample_id") or "")
            print(
                f"[pass 1] {index}/{len(source_rows)} {sample_id}",
                flush=True,
            )
            process(row, 1, condition_executor)
        retry_ids = set(failures)
        for index, row in enumerate(source_rows, 1):
            sample_id = str(row.get("sample_id") or "")
            if sample_id not in retry_ids:
                continue
            print(
                f"[pass 2] {index}/{len(source_rows)} {sample_id}",
                flush=True,
            )
            process(row, 2, condition_executor)

    complete = (
        (not need_answer or len(answer_rows) == len(source_rows))
        and (not need_private or len(private_rows) == len(source_rows))
        and len(shared_rows) == len(source_rows)
    )
    final_status = "COMPLETE" if complete and not failures else "COMPLETE_WITH_FAILURES"
    _write_status(
        status_path,
        status=final_status,
        total=len(source_rows),
        answer_count=len(answer_rows),
        private_count=len(private_rows),
        shared_count=len(shared_rows),
        failures=failures,
        client=client,
    )
    return 0 if final_status == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
