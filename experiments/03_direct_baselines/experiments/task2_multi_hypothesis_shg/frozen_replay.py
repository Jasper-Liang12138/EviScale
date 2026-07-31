from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from eviscale.adapters.task2 import filter_samples, load_manifest
from eviscale.config import AHAConfig
from eviscale.contracts import (
    AHAResult,
    FilteredVisualCase,
    ProblemInstance,
    SkillBankArtifact,
    SkillAdmissionAudit,
    iter_hypotheses,
)
from eviscale.experience_admission import (
    filter_visual_case,
    parse_skill_gate_audits,
    prepare_admitted_skill_cards,
    retrieve_skill_cards,
    retrieve_visual_case,
)
from eviscale.hypothesis_generation import (
    request_baseline_hypotheses,
    request_raw_hypotheses,
    request_skill_hypotheses,
)
from eviscale.pipeline import (
    _load_signatures,
    _run_adjudication,
    attach_llm_call_stats,
    attach_report_metadata,
)
from eviscale.reporting import append_result_trace, summarize_results
from eviscale.semantics import StanzaSemanticParser
from eviscale.vlm_client import OpenRouterVLM


class FrozenAdmissionMismatch(ValueError):
    """The deterministic reconstruction no longer matches the source trace."""


def select_source_rows(
    rows: Sequence[Dict[str, Any]], *, limit: int,
) -> list[Dict[str, Any]]:
    sample_ids = [str(row.get("sample_id") or "") for row in rows]
    if any(not sample_id for sample_id in sample_ids):
        raise ValueError("source trace contains an empty sample ID")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("source trace contains duplicate sample IDs")
    return list(rows[:limit] if limit else rows)


def select_occurrence_rows(
    source_rows: Sequence[Dict[str, Any]], pilot: Dict[str, Any],
) -> list[Dict[str, Any]]:
    source_by_id = {
        str(row.get("sample_id") or ""): row for row in source_rows
    }
    cases = pilot.get("cases")
    if not isinstance(cases, list):
        raise ValueError("pilot manifest requires cases")
    output = []
    occurrence_ids = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("pilot cases must be objects")
        occurrence_id = str(case.get("occurrence_id") or "")
        sample_id = str(case.get("sample_id") or "")
        if not occurrence_id or occurrence_id in occurrence_ids:
            raise ValueError("pilot occurrence IDs must be unique and non-empty")
        if sample_id not in source_by_id:
            raise ValueError(f"pilot sample is absent from source trace: {sample_id}")
        occurrence_ids.add(occurrence_id)
        row = deepcopy(source_by_id[sample_id])
        row["_occurrence_id"] = occurrence_id
        row["_pilot_role"] = str(case.get("role") or "")
        output.append(row)
    return output


def validate_resume_prefix(
    selected_sample_ids: Sequence[str], resumed_sample_ids: Sequence[str],
) -> None:
    expected = list(selected_sample_ids[:len(resumed_sample_ids)])
    if list(resumed_sample_ids) != expected:
        raise ValueError("resume trace must be an exact prefix of selected samples")


def frozen_admission_digest(rows: Sequence[Dict[str, Any]]) -> str:
    payload = [
        {
            "sample_id": str(row.get("sample_id") or ""),
            "admission": row.get("admission") if isinstance(row.get("admission"), dict) else {},
        }
        for row in rows
    ]
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class FrozenAdmission:
    exemplar: ProblemInstance | None
    filtered_visual_case: FilteredVisualCase
    admitted_skill_cards: list[Dict[str, Any]]
    admitted_skill_audits: list[SkillAdmissionAudit]
    retrieved_skill_cards: list[Dict[str, Any]]


@dataclass(frozen=True)
class FrozenReplayPaths:
    manifest: Path
    source_trace: Path
    skill_bank: Path
    signature_cache: Path
    image_root: Path
    report_out: Path
    trace_out: Path
    pilot_manifest: Path | None = None
    failures_out: Path | None = None


def reconstruct_frozen_admission(
    *,
    sample: ProblemInstance,
    train_samples: Sequence[ProblemInstance],
    signatures: Mapping[str, Dict[str, Any]],
    bank: Dict[str, Any],
    source_admission: Dict[str, Any],
    skill_retrieval_top_k: int,
) -> FrozenAdmission:
    exemplar, raw_case = retrieve_visual_case(sample, train_samples, signatures)
    raw_audit = source_admission.get("raw_transfer_audit")
    if not isinstance(raw_audit, dict):
        raise FrozenAdmissionMismatch("source trace is missing Raw transfer audit")
    filtered_case = filter_visual_case(raw_case or {}, raw_audit)
    expected_raw_used = bool(source_admission.get("raw_transfer_used"))
    if filtered_case.raw_transfer_used != expected_raw_used:
        raise FrozenAdmissionMismatch("Raw transfer decision changed")

    retrieved = retrieve_skill_cards(
        bank,
        signatures.get(sample.sample_id, {}),
        top_k=skill_retrieval_top_k,
        question=sample.question,
        options=sample.options,
    )
    actual_retrieved_ids = [str(card.get("skill_id") or "") for card in retrieved]
    expected_retrieved_ids = [
        str(skill_id) for skill_id in source_admission.get("retrieved_skill_ids", [])
    ]
    if actual_retrieved_ids != expected_retrieved_ids:
        raise FrozenAdmissionMismatch(
            "retrieved Skill IDs changed: "
            f"expected={expected_retrieved_ids}, actual={actual_retrieved_ids}"
        )

    raw_skill_audits = source_admission.get("skill_admissions")
    if not isinstance(raw_skill_audits, list):
        raise FrozenAdmissionMismatch("source trace is missing Skill admission audits")
    parsed_audits = parse_skill_gate_audits(
        {"gate_results": raw_skill_audits}, retrieved,
    )
    audits_by_id = {audit.skill_id: audit for audit in parsed_audits}
    expected_admitted_ids = [
        str(skill_id) for skill_id in source_admission.get("admitted_skill_ids", [])
    ]
    missing_ids = [
        skill_id for skill_id in expected_admitted_ids if skill_id not in audits_by_id
    ]
    if missing_ids:
        raise FrozenAdmissionMismatch(
            f"admitted Skill IDs are absent from retrieval: {missing_ids}"
        )
    admitted_audits = [audits_by_id[skill_id] for skill_id in expected_admitted_ids]
    admitted_cards = prepare_admitted_skill_cards(
        retrieved,
        admitted_audits,
        signatures.get(sample.sample_id, {}),
    )
    if [str(card.get("skill_id") or "") for card in admitted_cards] != expected_admitted_ids:
        raise FrozenAdmissionMismatch("admitted Skill reconstruction changed")

    return FrozenAdmission(
        exemplar=exemplar,
        filtered_visual_case=filtered_case,
        admitted_skill_cards=admitted_cards,
        admitted_skill_audits=admitted_audits,
        retrieved_skill_cards=retrieved,
    )


def _jsonl_rows(path: Path) -> list[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _report(
    results: Sequence[AHAResult], client: OpenRouterVLM,
    bank_artifact: SkillBankArtifact, *, source_trace_sha256: str,
    source_admission_sha256: str,
    failures: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    report = attach_report_metadata(
        attach_llm_call_stats(summarize_results(results), client),
        skill_bank_version=bank_artifact.builder_version,
        skill_builder_id=bank_artifact.builder_id,
    )
    report["experiment"] = {
        "name": "multi-hypothesis-shg-v1",
        "frozen_stage": "experience_admission",
        "source_trace_sha256": source_trace_sha256,
        "source_admission_sha256": source_admission_sha256,
        "max_hypotheses_per_source": 2,
        "processed_occurrence_count": len(results) + len(failures),
        "e_only_failure_count": len(failures),
        "e_only_failure_cases": list(failures),
    }
    e_failure_rows = [
        row for row in results if row.admission.get("_pilot_role") == "e_failure"
    ]
    control_rows = [
        row for row in results if row.admission.get("_pilot_role") == "control"
    ]
    e_only_count = 0
    rank1_e_count = 0
    rank1_e_with_non_e_rank2 = 0
    for row in e_failure_rows:
        cards = list(iter_hypotheses(row.hypotheses))
        active_answers = {card.locked_answer for card in cards if card.locked_answer}
        e_only_count += int(active_answers == {"E"})
        for source in {card.source for card in cards}:
            source_cards = [card for card in cards if card.source == source]
            rank1 = next((card for card in source_cards if card.rank == 1), None)
            if rank1 is None or rank1.locked_answer != "E":
                continue
            rank1_e_count += 1
            rank1_e_with_non_e_rank2 += int(any(
                card.rank == 2 and card.locked_answer in {"A", "B", "C", "D"}
                for card in source_cards
            ))
    report["e_guard_pilot"] = {
        "e_failure_completed_count": len(e_failure_rows),
        "e_only_count": e_only_count,
        "rank1_e_source_count": rank1_e_count,
        "rank1_e_with_non_e_rank2_count": rank1_e_with_non_e_rank2,
        "rank1_e_non_e_rank2_rate": (
            rank1_e_with_non_e_rank2 / rank1_e_count if rank1_e_count else 1.0
        ),
        "control_completed_count": len(control_rows),
        "control_accuracy": (
            sum(row.decision.final_answer == row.gold_answer for row in control_rows)
            / len(control_rows) if control_rows else 0.0
        ),
    }
    return report


def run_frozen_shg_ccea(
    paths: FrozenReplayPaths,
    *,
    config: AHAConfig,
    train_limit: int,
    eval_limit: int,
    expected_source_count: int = 100,
) -> Dict[str, Any]:
    if config.max_hypotheses_per_source != 2:
        raise ValueError("Multi-Hypothesis replay requires two hypotheses per source")
    source_rows = _jsonl_rows(paths.source_trace)
    if expected_source_count and len(source_rows) != expected_source_count:
        raise ValueError(
            f"source trace count changed: expected {expected_source_count}, "
            f"found {len(source_rows)}"
        )
    if paths.pilot_manifest is not None:
        pilot = json.loads(paths.pilot_manifest.read_text(encoding="utf-8"))
        selected_rows = select_occurrence_rows(source_rows, pilot)
        if eval_limit and len(selected_rows) != eval_limit:
            raise ValueError(
                f"pilot occurrence count changed: expected {eval_limit}, "
                f"found {len(selected_rows)}"
            )
    else:
        selected_rows = select_source_rows(source_rows, limit=eval_limit)
    selected_ids = [
        str(row.get("_occurrence_id") or row["sample_id"])
        for row in selected_rows
    ]
    source_trace_sha256 = _file_sha256(paths.source_trace)
    source_admission_sha256 = frozen_admission_digest(selected_rows)

    all_samples = load_manifest(paths.manifest)
    samples_by_id = {sample.sample_id: sample for sample in all_samples}
    missing_samples = [
        str(row["sample_id"]) for row in selected_rows
        if str(row["sample_id"]) not in samples_by_id
    ]
    if missing_samples:
        raise ValueError(f"source samples are absent from manifest: {missing_samples}")
    train = filter_samples(
        all_samples, split="train", task="task2", question_type="choice",
        limit=train_limit,
    )
    signatures = _load_signatures(paths.signature_cache)
    bank_artifact = SkillBankArtifact.from_payload(
        json.loads(paths.skill_bank.read_text(encoding="utf-8"))
    )
    bank = bank_artifact.to_payload()

    paths.report_out.parent.mkdir(parents=True, exist_ok=True)
    paths.trace_out.parent.mkdir(parents=True, exist_ok=True)
    failures_path = paths.failures_out or paths.report_out.with_name("e_only_failures.jsonl")
    resumed = (
        [AHAResult.from_payload(row) for row in _jsonl_rows(paths.trace_out)]
        if paths.trace_out.exists() else []
    )
    failures = _jsonl_rows(failures_path) if failures_path.exists() else []
    failed_ids = {str(row.get("occurrence_id") or "") for row in failures}
    resumed_ids = [result.sample_id for result in resumed]
    if resumed_ids != [sample_id for sample_id in selected_ids if sample_id in set(resumed_ids)]:
        raise ValueError("resume trace order does not match selected occurrences")
    if set(resumed_ids) & failed_ids:
        raise ValueError("an occurrence cannot be both completed and E-only failed")
    results = list(resumed)
    completed_ids = {result.sample_id for result in results}
    client = OpenRouterVLM(model=config.model, image_root=paths.image_root)
    semantic_parser = StanzaSemanticParser()

    for index, source_row in enumerate(selected_rows, 1):
        source_sample_id = str(source_row["sample_id"])
        occurrence_id = str(source_row.get("_occurrence_id") or source_sample_id)
        if occurrence_id in completed_ids or occurrence_id in failed_ids:
            continue
        sample = samples_by_id[source_sample_id]
        source_admission = source_row.get("admission")
        if not isinstance(source_admission, dict):
            raise FrozenAdmissionMismatch(
                f"{sample.sample_id} source trace is missing admission data"
            )
        frozen = reconstruct_frozen_admission(
            sample=sample,
            train_samples=train,
            signatures=signatures,
            bank=bank,
            source_admission=source_admission,
            skill_retrieval_top_k=config.skill_retrieval_top_k,
        )
        hypotheses = {
            "baseline": request_baseline_hypotheses(
                client, sample,
                max_tokens=config.token_budgets.candidate,
                max_hypotheses=2,
            ),
            "raw": request_raw_hypotheses(
                client, sample, frozen.exemplar, frozen.filtered_visual_case,
                max_tokens=config.token_budgets.candidate,
                max_hypotheses=2,
            ),
            "skill": request_skill_hypotheses(
                client, sample, frozen.admitted_skill_cards,
                frozen.admitted_skill_audits,
                max_tokens=config.token_budgets.candidate,
                max_hypotheses=2,
            ),
        }
        try:
            decision, adjudication = _run_adjudication(
                client, sample, hypotheses, config, semantic_parser,
            )
        except ValueError as error:
            if str(error) != "E was proposed but the complete E gate did not pass":
                raise
            failure = {
                "occurrence_id": occurrence_id,
                "source_sample_id": source_sample_id,
                "role": str(source_row.get("_pilot_role") or ""),
                "error": str(error),
                "locked_answers": sorted({
                    card.locked_answer
                    for cards in hypotheses.values()
                    for card in cards
                    if card.locked_answer
                }),
            }
            failures_path.parent.mkdir(parents=True, exist_ok=True)
            with failures_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(failure, ensure_ascii=False) + "\n")
            failures.append(failure)
            failed_ids.add(occurrence_id)
            partial = _report(
                results, client, bank_artifact,
                source_trace_sha256=source_trace_sha256,
                source_admission_sha256=source_admission_sha256,
                failures=failures,
            )
            paths.report_out.with_suffix(".partial.json").write_text(
                json.dumps(partial, ensure_ascii=False, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
            print(
                f"[e-only] {index}/{len(selected_rows)} {occurrence_id}",
                flush=True,
            )
            continue
        admission = deepcopy(source_admission)
        admission["frozen_from_source_trace"] = True
        admission["source_trace_sha256"] = source_trace_sha256
        admission["source_sample_id"] = source_sample_id
        admission["_pilot_role"] = str(source_row.get("_pilot_role") or "")
        result = AHAResult(
            sample_id=occurrence_id,
            gold_answer=str(sample.answer or "").upper(),
            hypotheses=hypotheses,
            decision=decision,
            admission=admission,
            adjudication=adjudication,
        )
        results.append(result)
        append_result_trace(paths.trace_out, result)
        partial = _report(
            results, client, bank_artifact,
            source_trace_sha256=source_trace_sha256,
            source_admission_sha256=source_admission_sha256,
            failures=failures,
        )
        paths.report_out.with_suffix(".partial.json").write_text(
            json.dumps(partial, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        print(
            f"[multi-shg] {index}/{len(selected_rows)} {occurrence_id} "
            f"strict={partial['strict_answer_accuracy']:.3f} "
            f"rank1_oracle={partial['rank1_candidate_oracle']:.3f} "
            f"top2_oracle={partial['top2_candidate_oracle']:.3f}",
            flush=True,
        )

    report = _report(
        results, client, bank_artifact,
        source_trace_sha256=source_trace_sha256,
        source_admission_sha256=source_admission_sha256,
        failures=failures,
    )
    paths.report_out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return report
