#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eviscale.adapters.registry import create_adapter
from eviscale.budgeting import estimate_text_tokens, evidence_fusion_output_tokens
from eviscale.config import EviScaleConfig, SamplingConfig
from eviscale.contracts import SourceHypothesis
from eviscale.evidence_fusion import (
    EvidenceFusionResult,
    EvidenceProposal,
    apply_evidence_fusion,
    collect_evidence_proposals,
    evidence_fusion_schema,
)
from eviscale.pipeline import EviScalePipeline
from eviscale.runtime import (
    JsonArtifactWriter,
    apply_representation_cache,
    load_representation_cache,
)
from eviscale.vlm_client import OpenRouterVLM


PAPER_DUPLICATION_FACTORS = (1, 2, 4)
PAPER_CONDITIONS = ("fusion", "no_fusion")


class EmptyStore:
    def list_for(self, query):
        del query
        return ()


def _rows(path: Path) -> Iterable[dict[str, Any]]:
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if isinstance(payload, dict):
            yield payload


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def duplicate_proposals(
    proposals: Sequence[EvidenceProposal],
    *,
    factor: int,
) -> list[EvidenceProposal]:
    if factor not in PAPER_DUPLICATION_FACTORS:
        raise ValueError(
            f"duplication factor must be one of {PAPER_DUPLICATION_FACTORS}"
        )
    duplicated: list[EvidenceProposal] = []
    for proposal in proposals:
        for duplication_index in range(factor):
            metadata = dict(proposal.metadata or {})
            metadata.update({
                "original_proposal_id": proposal.proposal_id,
                "duplication_index": duplication_index,
                "duplication_factor": factor,
            })
            duplicated.append(replace(
                proposal,
                proposal_id=f"{proposal.proposal_id}__d{duplication_index + 1}",
                metadata=metadata,
            ))
    return sorted(duplicated, key=lambda row: row.proposal_id)


def _duplication_factor(proposals: Sequence[EvidenceProposal]) -> int:
    factors = {
        int((row.metadata or {}).get("duplication_factor") or 1)
        for row in proposals
    }
    return next(iter(factors)) if len(factors) == 1 else 1


def apply_condition_fusion(
    *,
    sample_id: str,
    proposals: Sequence[EvidenceProposal],
    fusion_enabled: bool,
    merge_payload: Mapping[str, Any] | None,
    fallback_reason: str = "",
) -> EvidenceFusionResult:
    payload = dict(merge_payload or {"merge_groups": []})
    if not fusion_enabled:
        payload = {"merge_groups": []}
        fallback_reason = ""
    result = apply_evidence_fusion(
        sample_id,
        proposals,
        payload,
        fallback_reason=fallback_reason,
    )
    result.diagnostics.update({
        "condition": "fusion" if fusion_enabled else "no_fusion",
        "duplication_factor": _duplication_factor(proposals),
        "duplicated_proposal_count": len(proposals),
    })
    return result


def summarize_condition_rows(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, int | float]:
    sample_count = len(rows)
    correct_count = sum(
        str(row.get("prediction") or "") == str(row.get("gold") or "")
        for row in rows
    )
    covered_count = sum(
        str(row.get("gold") or "") in {
            str(answer) for answer in row.get("candidate_answers", [])
        }
        for row in rows
    )
    regret_count = sum(
        str(row.get("gold") or "") in {
            str(answer) for answer in row.get("candidate_answers", [])
        }
        and str(row.get("prediction") or "") != str(row.get("gold") or "")
        for row in rows
    )
    forced_choice_count = sum(bool(row.get("forced_choice_used")) for row in rows)
    return {
        "sample_count": sample_count,
        "correct_count": correct_count,
        "accuracy": correct_count / sample_count if sample_count else 0.0,
        "covered_count": covered_count,
        "candidate_coverage": covered_count / sample_count if sample_count else 0.0,
        "selection_regret_count": regret_count,
        "selection_regret": regret_count / sample_count if sample_count else 0.0,
        "forced_choice_count": forced_choice_count,
        "forced_choice_rate": (
            forced_choice_count / sample_count if sample_count else 0.0
        ),
    }


class DuplicationFusionPipeline(EviScalePipeline):
    def __init__(
        self,
        *,
        duplication_factor: int,
        fusion_enabled: bool,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if duplication_factor not in PAPER_DUPLICATION_FACTORS:
            raise ValueError("unsupported duplication factor")
        self.duplication_factor = duplication_factor
        self.fusion_enabled = fusion_enabled

    def _fuse_evidence(
        self,
        query,
        hypotheses: Mapping[str, SourceHypothesis],
    ) -> EvidenceFusionResult:
        original = collect_evidence_proposals(query.sample_id, hypotheses)
        proposals = duplicate_proposals(
            original,
            factor=self.duplication_factor,
        )
        if not self.fusion_enabled or len(proposals) <= 1:
            result = apply_condition_fusion(
                sample_id=query.sample_id,
                proposals=proposals,
                fusion_enabled=self.fusion_enabled,
                merge_payload={"merge_groups": []},
            )
            result.diagnostics["vlm_skipped"] = True
            return result

        system, prompt = self.prompts.plan_evidence_fusion(proposals)
        input_budget = {
            "estimated_input_tokens": estimate_text_tokens(prompt),
            "input_token_limit": self.config.input_budgets.evidence_fusion,
        }
        input_budget["protected_over_budget"] = (
            input_budget["estimated_input_tokens"]
            > input_budget["input_token_limit"]
        )
        try:
            payload = self._json(
                system=system,
                prompt=prompt,
                query=query,
                max_tokens=evidence_fusion_output_tokens(len(proposals)),
                retry_max_tokens=self.config.token_budgets.evidence_fusion_retry,
                required_keys={"merge_groups"},
                image_paths=(),
                response_schema=evidence_fusion_schema([
                    row.proposal_id for row in proposals
                ]),
                sampling_role="evidence_fusion",
            )
            result = apply_condition_fusion(
                sample_id=query.sample_id,
                proposals=proposals,
                fusion_enabled=True,
                merge_payload=payload,
            )
        except Exception as error:
            result = apply_condition_fusion(
                sample_id=query.sample_id,
                proposals=proposals,
                fusion_enabled=True,
                merge_payload={"merge_groups": []},
                fallback_reason=f"{type(error).__name__}:{error}",
            )
        result.diagnostics["vlm_skipped"] = False
        result.diagnostics["input_budget"] = input_budget
        return result


def _candidate_answers(
    hypotheses: Mapping[str, SourceHypothesis],
) -> list[str]:
    return sorted({
        hypothesis.locked_answer.answer_id
        for hypothesis in hypotheses.values()
        if hypothesis.locked_answer is not None and not hypothesis.abstain
    })


def _load_inputs(
    *,
    manifest: Path,
    trace_in: Path,
    signature_cache: Path,
    selected_ids: set[str],
):
    adapter = create_adapter("pcb_bench.task2")
    problems = list(adapter.dataset_codec.load(manifest))
    cache = load_representation_cache(
        signature_cache,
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
    prepared = []
    for row in _rows(trace_in):
        sample_id = str(row.get("sample_id") or "")
        if selected_ids and sample_id not in selected_ids:
            continue
        problem = problem_by_id.get(sample_id)
        raw_hypotheses = row.get("hypotheses")
        if problem is None or not isinstance(raw_hypotheses, Mapping):
            continue
        hypotheses = {
            str(source): SourceHypothesis.from_payload(str(source), dict(payload))
            for source, payload in raw_hypotheses.items()
            if isinstance(payload, Mapping)
        }
        prepared.append((row, problem, hypotheses))
    if selected_ids:
        found = {problem.sample_id for _, problem, _ in prepared}
        missing = selected_ids - found
        if missing:
            raise ValueError(f"selected sample IDs are missing: {sorted(missing)}")
    return adapter, prepared


def _completed_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {
        str(row.get("sample_id") or "")
        for row in _rows(path)
        if row.get("sample_id")
    }


def _run_condition(
    *,
    adapter,
    prepared,
    output_dir: Path,
    image_root: Path,
    model: str,
    sampling: SamplingConfig,
    duplication_factor: int,
    fusion_enabled: bool,
    resume: bool,
) -> dict[str, Any]:
    records_path = output_dir / "records.jsonl"
    failures_path = output_dir / "failures.jsonl"
    if output_dir.exists() and not resume:
        raise ValueError(f"condition output exists; use --resume: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    completed = _completed_ids(records_path) if resume else set()
    client = OpenRouterVLM(model=model, image_root=image_root)
    pipeline = DuplicationFusionPipeline(
        duplication_factor=duplication_factor,
        fusion_enabled=fusion_enabled,
        adapter=adapter,
        client=client,
        experience_store=EmptyStore(),
        skill_store=EmptyStore(),
        artifact_writer=JsonArtifactWriter(output_dir),
        config=EviScaleConfig(
            model=model,
            max_audit_rounds=1,
            sampling=sampling,
        ),
    )
    for source_row, problem, hypotheses in prepared:
        if problem.sample_id in completed:
            continue
        try:
            result = pipeline.run_problem(
                problem,
                initial_hypotheses=hypotheses,
                initial_admission=(
                    source_row.get("admission")
                    if isinstance(source_row.get("admission"), Mapping)
                    else {}
                ),
            )
            fusion_diagnostics = dict(
                result.adjudication.get("evidence_fusion_diagnostics") or {}
            )
            _append_jsonl(records_path, {
                "sample_id": problem.sample_id,
                "gold": (
                    problem.gold_answer.answer_id
                    if problem.gold_answer is not None
                    else None
                ),
                "prediction": result.decision.final_answer,
                "candidate_answers": _candidate_answers(hypotheses),
                "forced_choice_used": result.decision.forced_choice_used,
                "fusion_fallback_used": bool(
                    fusion_diagnostics.get("fallback_used")
                ),
                "fusion_diagnostics": fusion_diagnostics,
            })
        except Exception as error:
            _append_jsonl(failures_path, {
                "sample_id": problem.sample_id,
                "error_type": type(error).__name__,
                "error": str(error),
            })

    rows = list(_rows(records_path)) if records_path.is_file() else []
    failures = list(_rows(failures_path)) if failures_path.is_file() else []
    report = {
        "condition": "fusion" if fusion_enabled else "no_fusion",
        "duplication_factor": duplication_factor,
        **summarize_condition_rows(rows),
        "failure_count": len(failures),
        "fusion_fallback_count": sum(
            bool(row.get("fusion_fallback_used")) for row in rows
        ),
        "model": model,
        "llm_calls": client.call_stats(),
    }
    _write_json(output_dir / "report.json", report)
    return report


def _load_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("experiment config must be a mapping")
    factors = tuple(int(value) for value in payload.get("duplication_factors", ()))
    conditions = tuple(str(value) for value in payload.get("conditions", ()))
    if factors != PAPER_DUPLICATION_FACTORS:
        raise ValueError("config must use duplication factors 1, 2, and 4")
    if conditions != PAPER_CONDITIONS:
        raise ValueError("config must use fusion and no_fusion conditions")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    default_config = Path(__file__).resolve().parents[1] / "configs" / "experiment.yaml"
    parser = argparse.ArgumentParser(
        description="Run the frozen-evidence duplication and fusion ablation."
    )
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--trace-in", type=Path, required=True)
    parser.add_argument("--signature-cache", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    config = _load_config(args.config)
    adapter, prepared = _load_inputs(
        manifest=args.manifest,
        trace_in=args.trace_in,
        signature_cache=args.signature_cache,
        selected_ids=set(args.sample_id),
    )
    if not prepared:
        parser.error("no successful frozen source rows were loaded")
    sampling = SamplingConfig.from_mapping(config.get("sampling"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for factor in PAPER_DUPLICATION_FACTORS:
        for condition in PAPER_CONDITIONS:
            reports.append(_run_condition(
                adapter=adapter,
                prepared=prepared,
                output_dir=args.out_dir / f"x{factor}" / condition,
                image_root=args.image_root,
                model=str(config["model"]),
                sampling=sampling,
                duplication_factor=factor,
                fusion_enabled=condition == "fusion",
                resume=args.resume,
            ))
    _write_json(args.out_dir / "report.json", {
        "experiment": "evidence_duplication_and_fusion",
        "source_trace": str(args.trace_in),
        "source_trace_sha256": _sha256(args.trace_in),
        "conditions": reports,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
