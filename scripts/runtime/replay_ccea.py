#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eviscale.adapters.registry import create_adapter
from eviscale.config import EviScaleConfig, SAMPLING_PARAMETERS
from eviscale.contracts import AnswerValue, ExperienceRecord, SourceHypothesis
from eviscale.pipeline import EVISCALE_VERSION, CCEA_VERSION, EviScalePipeline
from eviscale.reporting import summarize_results
from eviscale.runtime import (
    JsonArtifactWriter,
    MemoryExperienceStore,
    SkillBankStore,
    apply_representation_cache,
    load_representation_cache,
)
from eviscale.vlm_client import OpenRouterVLM


def _rows(path: Path) -> Iterable[Dict[str, Any]]:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            payload = json.loads(line)
            if isinstance(payload, dict):
                yield payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _locked_hypothesis(
    source: str,
    payload: Mapping[str, Any],
    option_by_id: Mapping[str, Any],
) -> SourceHypothesis:
    raw_answer = payload.get("locked_answer") or payload.get("answer")
    if isinstance(raw_answer, Mapping):
        answer = AnswerValue.from_dict(dict(raw_answer))
    else:
        answer_id = str(raw_answer or "").strip().upper()
        answer = (
            AnswerValue.for_option(option_by_id[answer_id])
            if answer_id in option_by_id
            else None
        )
    return SourceHypothesis(
        source=source,
        locked_answer=answer,
        observations=list(payload.get("observations") or []),
        claims=list(payload.get("claims") or []),
        reason=str(payload.get("reason") or ""),
        provenance=dict(payload.get("provenance") or {}),
        abstain=answer is None,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay CCEA from frozen first-round SourceHypotheses."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--trace-in", type=Path, required=True)
    parser.add_argument("--skill-bank", type=Path, required=True)
    parser.add_argument("--signature-cache", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--train-limit", type=int, default=170)
    parser.add_argument("--audit-rounds", type=int, choices=(1, 2), default=2)
    parser.add_argument("--model", default=EviScaleConfig().model)
    parser.add_argument(
        "--blind-ccea-ids",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--expected-source-trace-sha256", default="")
    parser.add_argument("--expected-candidate-digest", default="")
    args = parser.parse_args(argv)

    source_trace_sha256 = _sha256(args.trace_in)
    if (
        args.expected_source_trace_sha256
        and source_trace_sha256 != args.expected_source_trace_sha256
    ):
        parser.error("source trace SHA256 does not match the locked experiment input")

    adapter = create_adapter("pcb_bench.task2")
    problems = list(adapter.dataset_codec.load(args.manifest))
    cache = load_representation_cache(
        args.signature_cache,
        adapter_id=adapter.identity,
        adapter_version=str(adapter.version),
        schema_version="default",
    )
    problems = apply_representation_cache(
        problems,
        cache,
        adapter_id=adapter.identity,
        adapter_version=str(adapter.version),
        schema_version="default",
    )
    problem_by_id = {problem.sample_id: problem for problem in problems}
    train = [problem for problem in problems if problem.split == "train"][: args.train_limit]
    experiences = [
        ExperienceRecord(
            experience_id=problem.sample_id,
            problem=problem.to_inference_input(),
            answer=problem.gold_answer,
        )
        for problem in train
        if problem.gold_answer is not None
    ]
    selected = set(args.sample_id)
    source_rows = [
        row
        for row in _rows(args.trace_in)
        if not selected or str(row.get("sample_id") or "") in selected
    ]
    if selected and len(source_rows) != len(selected):
        found = {str(row.get("sample_id") or "") for row in source_rows}
        parser.error(f"missing selected sample ids: {sorted(selected - found)}")

    candidate_digest = hashlib.sha256()
    prepared_rows = []
    for row in source_rows:
        sample_id = str(row.get("sample_id") or "")
        problem = problem_by_id.get(sample_id)
        if problem is None:
            raise ValueError(f"trace sample not found in manifest: {sample_id}")
        raw_hypotheses = row.get("hypotheses")
        if not isinstance(raw_hypotheses, Mapping):
            raise ValueError(f"trace has no hypotheses: {sample_id}")
        option_by_id = {option.option_id: option for option in problem.options}
        hypotheses = {
            str(source): _locked_hypothesis(str(source), payload, option_by_id)
            for source, payload in raw_hypotheses.items()
            if isinstance(payload, Mapping)
        }
        digest_payload = {
            source: hypothesis.to_dict()
            for source, hypothesis in sorted(hypotheses.items())
        }
        candidate_digest.update(
            json.dumps(
                digest_payload, sort_keys=True, ensure_ascii=False
            ).encode("utf-8")
        )
        prepared_rows.append((row, problem, hypotheses))
    candidate_digest_value = candidate_digest.hexdigest()
    if (
        args.expected_candidate_digest
        and candidate_digest_value != args.expected_candidate_digest
    ):
        parser.error("Candidate digest does not match the locked experiment input")

    if args.out_dir.exists():
        parser.error(f"output directory already exists: {args.out_dir}")
    args.out_dir.mkdir(parents=True)
    status_path = args.out_dir / "status.json"
    status_path.write_text('{"status":"RUNNING"}\n', encoding="utf-8")

    client = OpenRouterVLM(model=args.model, image_root=args.image_root)
    writer = JsonArtifactWriter(args.out_dir)
    pipeline = EviScalePipeline(
        adapter=adapter,
        client=client,
        experience_store=MemoryExperienceStore(experiences),
        skill_store=SkillBankStore(args.skill_bank),
        artifact_writer=writer,
        config=EviScaleConfig(
            model=args.model,
            max_audit_rounds=args.audit_rounds,
            blind_ccea_ids=args.blind_ccea_ids,
        ),
    )
    results = []
    try:
        for index, (row, problem, hypotheses) in enumerate(prepared_rows, 1):
            sample_id = str(row.get("sample_id") or "")
            print(f"[replay] {index}/{len(source_rows)} {sample_id}", flush=True)
            results.append(pipeline.run_problem(
                problem,
                initial_hypotheses=hypotheses,
                initial_admission=(
                    row.get("admission")
                    if isinstance(row.get("admission"), Mapping)
                    else {}
                ),
            ))
    except Exception as error:
        status_path.write_text(
            json.dumps({"status": "FAILED", "error": str(error)}) + "\n",
            encoding="utf-8",
        )
        raise

    report = summarize_results(results, adapter=adapter)
    report.update({
        "eviscale_version": EVISCALE_VERSION,
        "ccea_version": CCEA_VERSION,
        "audit_rounds": args.audit_rounds,
        "blind_ccea_ids": args.blind_ccea_ids,
        "source_trace": str(args.trace_in),
        "source_trace_sha256": source_trace_sha256,
        "candidate_digest": candidate_digest_value,
        "sampling_parameters": {
            role: asdict(parameters)
            for role, parameters in SAMPLING_PARAMETERS.items()
        },
        "llm_calls": client.call_stats(),
    })
    writer.write_report(report)
    status_path.write_text('{"status":"COMPLETE"}\n', encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
