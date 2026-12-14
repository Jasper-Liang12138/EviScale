#!/usr/bin/env python3
"""Formal CCEA dual-axis replay with cached independent Clause Verifier calls.

EA, SHG, and Evidence Fusion are frozen from the source trace. Clause Verdicts
are re-queried for each unique evidence-source subset, then Python decisions are
replayed for all compatible candidate-source subsets.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eviscale.adapters.registry import create_adapter  # noqa: E402
from eviscale.budgeting import estimate_text_tokens  # noqa: E402
from eviscale.config import EviScaleConfig  # noqa: E402
from eviscale.contracts import AtomicEvidence  # noqa: E402
from eviscale.prompting import (  # noqa: E402
    CCEAPromptMask,
    PromptComposer,
    compact_retry,
)
from eviscale.stages.evidence_adjudication import (  # noqa: E402
    build_answer_bundles,
    clause_verdict_schema,
    parse_clause_verdict,
    select_by_evidence,
)
from eviscale.vlm_client import OpenRouterVLM  # noqa: E402

from run_ccea_dual_axis import (  # noqa: E402
    SOURCES,
    _bundle_dict,
    _clauses,
    _decision_dict,
    _force_singleton,
    _semantics,
    _with_special_e,
    candidate_view,
    load_jsonl,
    restricted_evidence,
    source_subsets,
    summarize_subset,
    write_json,
    write_jsonl,
    write_reports,
)


EVIDENCE_SUBSETS = [
    tuple(source for source in sources)
    for size in range(1, len(SOURCES) + 1)
    for sources in itertools.combinations(SOURCES, size)
]


def _payload(response: Any) -> Mapping[str, Any]:
    payload = response.payload if hasattr(response, "payload") else response
    if not isinstance(payload, Mapping):
        raise ValueError("VLM response must contain a JSON object")
    return payload


def _cache_key(sample_id: str, evidence_sources: Sequence[str]) -> str:
    return f"{sample_id}::E-{'+'.join(evidence_sources)}"


def _evidence_rows(
    row: Mapping[str, Any],
    evidence_sources: Sequence[str],
) -> tuple[list[AtomicEvidence], Dict[str, Any]]:
    raw_rows, diagnostics = restricted_evidence(row, evidence_sources)
    evidence = [
        AtomicEvidence(
            evidence_id=str(item.get("evidence_id") or ""),
            text=str(item.get("text") or ""),
            dimension=str(item.get("dimension") or ""),
            proposed_by=[str(value) for value in item.get("proposed_by", [])],
            evidence_type=str(item.get("evidence_type") or "VISUAL_FACT"),
            metadata=dict(item.get("metadata") or {}),
        )
        for item in raw_rows
        if item.get("evidence_id")
    ]
    return evidence, diagnostics


def _digest_evidence(evidence: Sequence[AtomicEvidence]) -> str:
    payload = [
        {
            "evidence_id": row.evidence_id,
            "text": row.text,
            "dimension": row.dimension,
            "evidence_type": row.evidence_type,
            "metadata": row.metadata,
        }
        for row in evidence
    ]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _load_cache(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    cache: Dict[str, Dict[str, Any]] = {}
    for row in load_jsonl(path):
        key = str(row.get("cache_key") or "")
        if key:
            cache[key] = row
    return cache


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _problem_map(adapter: Any, manifest: Path) -> Dict[str, Any]:
    return {
        problem.sample_id: problem
        for problem in adapter.dataset_codec.load(manifest)
    }


def _query_images(problem: Any) -> tuple[str, ...]:
    return tuple(
        asset.uri
        for asset in problem.to_inference_input().media_assets
        if asset.uri
    )


def _verify_evidence_subset(
    *,
    row: Mapping[str, Any],
    problem: Any,
    evidence_sources: Sequence[str],
    client: OpenRouterVLM,
    prompts: PromptComposer,
    config: EviScaleConfig,
) -> Dict[str, Any]:
    sample_id = str(row.get("sample_id") or "")
    evidence, diagnostics = _evidence_rows(row, evidence_sources)
    adjudication = row.get("adjudication") or {}
    clauses = _clauses(adjudication)
    ordered_clauses = sorted(
        (clause for rows in clauses.values() for clause in rows),
        key=lambda clause: clause.clause_id,
    )
    query = problem.to_inference_input()
    _, full_candidate_ids = candidate_view(row, SOURCES)
    mask = CCEAPromptMask.create(
        query,
        full_candidate_ids,
        clauses,
        opaque=True,
    )
    valid_evidence_ids = {item.evidence_id for item in evidence}
    image_paths = _query_images(problem)
    started = time.perf_counter()

    def verify(clause: Any) -> tuple[str, Dict[str, Any], Dict[str, Any]]:
        system, prompt = prompts.clause_verifier(
            evidence,
            clause,
            mask=mask,
        )
        opaque_clause_id = mask.encode_clause(clause.clause_id)
        raw = client.generate_json(
            prompt=prompt,
            repair_prompt=compact_retry(prompt),
            system=system,
            image_paths=image_paths,
            max_tokens=config.token_budgets.clause_verifier,
            retry_max_tokens=config.token_budgets.clause_verifier_retry,
            required_keys={
                "clause_id",
                "truth",
                "decisive_evidence_ids",
                "opposing_evidence_ids",
                "rejected_evidence",
                "nei_reason",
            },
            response_schema=clause_verdict_schema(
                opaque_clause_id,
                sorted(valid_evidence_ids),
            ),
            **config.sampling.clause_verifier.to_kwargs(),
        )
        decoded = mask.decode_clause_verdict(_payload(raw))
        verdict = parse_clause_verdict(
            decoded,
            clause_id=clause.clause_id,
            evidence_ids=valid_evidence_ids,
        )
        budget = {
            "clause_id": clause.clause_id,
            "estimated_input_tokens": estimate_text_tokens(prompt),
            "input_token_limit": config.input_budgets.clause_verifier,
        }
        budget["protected_over_budget"] = (
            budget["estimated_input_tokens"]
            > budget["input_token_limit"]
        )
        return clause.clause_id, dataclasses.asdict(verdict), budget

    verdicts: Dict[str, Dict[str, Any]] = {}
    budgets: list[Dict[str, Any]] = []
    with ThreadPoolExecutor(
        max_workers=min(
            config.concurrency.max_inflight_vlm_calls,
            max(1, len(ordered_clauses)),
        )
    ) as executor:
        futures = {
            clause.clause_id: executor.submit(verify, clause)
            for clause in ordered_clauses
        }
        for clause in ordered_clauses:
            clause_id, verdict, budget = futures[clause.clause_id].result()
            verdicts[clause_id] = verdict
            budgets.append(budget)

    return {
        "cache_key": _cache_key(sample_id, evidence_sources),
        "sample_id": sample_id,
        "evidence_sources": list(evidence_sources),
        "status": "COMPLETE",
        "evidence_pool": [dataclasses.asdict(item) for item in evidence],
        "evidence_diagnostics": diagnostics,
        "evidence_digest": _digest_evidence(evidence),
        "clause_verdicts": verdicts,
        "clause_verifier_input_budget": {
            "independent_call_count": len(ordered_clauses),
            "max_workers": min(
                config.concurrency.max_inflight_vlm_calls,
                max(1, len(ordered_clauses)),
            ),
            "calls": budgets,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }


def _formal_row(
    row: Mapping[str, Any],
    candidate_sources: Sequence[str],
    evidence_sources: Sequence[str],
    cache_record: Mapping[str, Any],
) -> Dict[str, Any]:
    candidate_answers, candidate_ids = candidate_view(row, candidate_sources)
    adjudication = row.get("adjudication") or {}
    clauses = _clauses(adjudication)
    semantics = _semantics(adjudication)
    verdicts = json.loads(json.dumps(cache_record.get("clause_verdicts") or {}))
    typed_bundles = build_answer_bundles(
        candidate_ids,
        clauses,
        verdicts,
        semantics=semantics,
    )
    special_ids = _with_special_e(
        candidate_ids,
        clauses,
        verdicts,
        semantics,
        typed_bundles,
    )
    decision_object = select_by_evidence(
        typed_bundles,
        proposed_answers=candidate_ids,
        special_candidate_ids=special_ids,
    )
    _force_singleton(decision_object)
    decision = _decision_dict(decision_object)
    gold = row.get("gold_answer") or {}
    gold_answer = str(
        gold.get("option_id") or gold.get("answer_id") or ""
    ).upper()
    final_answer = decision.get("final_answer")
    coverage = int(bool(gold_answer) and gold_answer in candidate_ids)
    accuracy = int(bool(final_answer) and final_answer == gold_answer)
    active_answers = {
        answer for answer in candidate_answers.values() if answer
    }
    correct_sources = [
        source
        for source, answer in candidate_answers.items()
        if answer == gold_answer
    ]
    return {
        "sample_id": str(row.get("sample_id") or ""),
        "candidate_sources": list(candidate_sources),
        "evidence_sources": list(evidence_sources),
        "candidate_answers": candidate_answers,
        "candidate_set": sorted(candidate_ids),
        "candidate_count": len(candidate_ids),
        "gold_answer": gold_answer,
        "final_answer": final_answer,
        "coverage": coverage,
        "candidate_oracle": coverage,
        "accuracy": accuracy,
        "selection_regret": coverage - accuracy,
        "oracle_gap": coverage - accuracy,
        "candidate_complementarity": int(
            coverage and bool(correct_sources) and len(active_answers) > 1
        ),
        "candidate_disagreement": int(len(active_answers) > 1),
        "decision": decision,
        "bundles": {
            answer: _bundle_dict(bundle)
            for answer, bundle in typed_bundles.items()
        },
        "clause_verdicts": verdicts,
        "evidence_pool": list(cache_record.get("evidence_pool") or []),
        "evidence_diagnostics": dict(
            cache_record.get("evidence_diagnostics") or {}
        ),
        "audit_trace": {
            "available": bool(
                ((adjudication.get("audit_loop") or {}).get("round_count"))
            ),
            "scope": "original_full_trace_not_subset_recomputed",
            "triggered": bool(
                (adjudication.get("audit_loop") or {}).get("retry_triggered")
            ),
            "recovered": bool(
                (adjudication.get("audit_loop") or {}).get("retry_triggered")
                and not adjudication.get("grounded_all_invalid")
            ),
            "round_count": int(
                (adjudication.get("audit_loop") or {}).get("round_count") or 1
            ),
        },
        "replay_mode": "formal_clause_verifier_replay",
        "vlm_selector_rerun": False,
        "full_cached_replay": False,
    }


def run(args: argparse.Namespace) -> Dict[str, Any]:
    trace_rows = load_jsonl(args.trace)
    if len(trace_rows) != 100:
        raise ValueError(f"expected 100 trace rows, found {len(trace_rows)}")
    manifest = source_subsets()
    adapter = create_adapter("pcb_bench.task2")
    problems = _problem_map(adapter, args.manifest)
    config = EviScaleConfig(model=args.model, blind_ccea_ids=True)
    prompts = PromptComposer(adapter)
    client = OpenRouterVLM(
        model=args.model,
        image_root=args.image_root,
        max_inflight=config.concurrency.max_inflight_vlm_calls,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    subset_dir = args.out_dir / "subset_traces"
    subset_dir.mkdir(exist_ok=True)
    cache_path = args.out_dir / "clause_verifier_cache.jsonl"
    failure_path = args.out_dir / "clause_verifier_failures.jsonl"
    status_path = args.out_dir / "run_status.json"
    write_json(status_path, {"status": "RUNNING"})
    cache = _load_cache(cache_path)
    failures = []
    for row_index, row in enumerate(trace_rows, 1):
        sample_id = str(row.get("sample_id") or "")
        problem = problems.get(sample_id)
        if problem is None:
            raise ValueError(f"trace sample not found in manifest: {sample_id}")
        for evidence_sources in EVIDENCE_SUBSETS:
            key = _cache_key(sample_id, evidence_sources)
            if cache.get(key, {}).get("status") == "COMPLETE":
                continue
            try:
                print(
                    f"[verifier] {row_index}/100 "
                    f"{sample_id} E={'+'.join(evidence_sources)}",
                    flush=True,
                )
                record = _verify_evidence_subset(
                    row=row,
                    problem=problem,
                    evidence_sources=evidence_sources,
                    client=client,
                    prompts=prompts,
                    config=config,
                )
                cache[key] = record
                _append_jsonl(cache_path, record)
            except Exception as error:
                failure = {
                    "cache_key": key,
                    "sample_id": sample_id,
                    "evidence_sources": list(evidence_sources),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                failures.append(failure)
                _append_jsonl(failure_path, failure)

    if failures:
        write_json(
            status_path,
            {
                "status": "FAILED",
                "error": "Clause Verifier failures remain",
                "failure_count": len(failures),
                "completed_cache_records": sum(
                    item.get("status") == "COMPLETE" for item in cache.values()
                ),
            },
        )
        return {
            "status": "FAILED",
            "failures": failures,
            "call_stats": client.call_stats(),
        }

    summaries: Dict[str, Dict[str, Any]] = {}
    for item in manifest:
        replayed = []
        for row in trace_rows:
            record = cache[_cache_key(row["sample_id"], item["evidence_sources"])]
            replayed.append(
                _formal_row(
                    row,
                    item["candidate_sources"],
                    item["evidence_sources"],
                    record,
                )
            )
        write_jsonl(
            subset_dir / f"{item['subset_id']}.jsonl",
            replayed,
        )
        summaries[item["subset_id"]] = summarize_subset(replayed)

    aggregate = write_reports(args.out_dir, manifest, summaries)
    aggregate["experiment"] = (
        "ccea_dual_axis_coverage_selection_regret_formal_verifier"
    )
    aggregate["replay_mode"] = "formal_clause_verifier_replay"
    aggregate["formal_verifier"] = {
        "unique_evidence_subsets": len(EVIDENCE_SUBSETS),
        "verifier_cache_reuse_across_candidate_subsets": True,
        "ea_rerun": False,
        "shg_rerun": False,
        "evidence_fusion_rerun": False,
        "contrastive_rerun": False,
        "strict_rerun": False,
        "sampling": config.sampling.clause_verifier.to_kwargs(),
        "selector_note": (
            "Python bundle and singleton selection replayed; unresolved "
            "multi-candidate ties are not sent to Contrastive or Strict."
        ),
        "call_stats": client.call_stats(),
    }
    write_json(args.out_dir / "triangular_results.json", aggregate)
    report_path = args.out_dir / "report.md"
    report = report_path.read_text(encoding="utf-8")
    report = report.replace(
        "# CCEA Dual-Axis Trace-Only Replay",
        "# CCEA Dual-Axis Formal Clause Verifier Replay",
    )
    report = report.replace(
        "本报告是 `704cc11` 的 conservative trace-only replay，不是新的 VLM Clause Verifier 实验。",
        "本报告是 `704cc11` 的 formal Clause Verifier replay；EA、SHG 和 Evidence Fusion 均来自冻结 trace。",
    )
    report = report.replace(
        "- 非完整配置不调用 Contrastive/Strict VLM；多候选未决时保留 `UNRESOLVED`。",
        "- 本轮只重跑 Independent Clause Verifier，不调用 Contrastive/Strict；多候选未决时保留 `UNRESOLVED`。",
    )
    report = report.replace(
        "- 缺失 decisive Evidence 的非 NEI Verdict 保守降为 `NEI`。",
        "- 每个唯一 Evidence 子集都重新调用 Independent Clause Verifier，不复用完整池 Verdict。",
    )
    report = report.replace(
        "- `(3,3)` 直接使用完整缓存的 Bundle、Verdict 和 Decision，作为 sanity check。",
        "- `(3,3)` 也重新调用 Clause Verifier；只有候选与 Grounded Evidence 来自冻结 trace。",
    )
    report = report.replace(
        "因此 Evidence Axis 的正式 Audit 结论需要 Clause Verifier formal re-run。",
        "本 formal replay 仍未重新运行 Audit Loop；Audit trigger/recovery 仅作为原 trace 参考。",
    )
    report = report.replace(
        "- 正式结论需要恢复原图并重新调用 Clause Verifier。",
        "- 本轮已恢复原图并重跑 Clause Verifier，但未重跑 Contrastive、Strict 或 Audit Loop。",
    )
    report_path.write_text(report, encoding="utf-8")
    write_json(
        status_path,
        {
            "status": "COMPLETE",
            "trace_rows": len(trace_rows),
            "subset_count": len(manifest),
            "sample_replays": len(trace_rows) * len(manifest),
            "verifier_cache_records": len(cache),
            "call_stats": client.call_stats(),
        },
    )
    return aggregate


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--model",
        default="qwen/qwen3-vl-30b-a3b-instruct",
    )
    args = parser.parse_args(argv)
    result = run(args)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if result.get("status") != "FAILED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
