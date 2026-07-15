from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from pcb_aha.adapters.task2 import filter_samples, load_manifest

from . import prompts
from .hypothesis_generation import request_baseline, request_raw, request_skill
from .evidence_adjudication import (
    align_evidence_to_answers, build_answer_bundles,
    normalize_atomic_observations, parse_program_option_clauses,
    run_contrastive_tie, run_forced_choice, select_by_evidence,
    verify_atomic_observations,
)
from .contracts import (
    ProblemInstance, SourceHypothesis, DecisionStatus, QuestionSemantics, AHAResult,
    SkillBankArtifact,
)
from .config import AHAConfig
from .reporting import append_result_trace, summarize_results
from .experience_admission import (
    duplicate_skill_id_count, infer_question_intent,
    filter_visual_case, parse_skill_gate_audits, prepare_admitted_skill_cards,
    retrieve_skill_cards, retrieve_visual_case, select_skills_with_forced,
)
from .vlm_client import JsonResponseError, OpenRouterVLM

AHA_VERSION = "v4.2"
CCEA_VERSION = "v4.2"
INFERENCE_SIGNATURE_FIELDS = {
    "package_shape",
    "pin_count",
    "pin_layout",
    "orientation",
    "component_form_factor",
    "salient_features",
    "relational_structure",
    "routing_pattern",
}


@dataclass
class RunPaths:
    manifest: Path
    out: Path
    bank_in: Path
    bank_out: Path
    trace_out: Path
    image_root: Path
    signature_cache: Path


@dataclass
class RunLimits:
    train: int = 80
    eval: int = 20
    eval_splits: tuple[str, ...] = ("val",)


def _options_map(sample: ProblemInstance) -> Dict[str, str]:
    return {str(key).upper(): str(value) for key, value in sample.options}


def select_evaluation_samples(
    samples: Sequence[ProblemInstance], *, splits: tuple[str, ...], limit: int
) -> List[ProblemInstance]:
    requested = set(splits)
    selected = [
        sample
        for sample in samples
        if sample.split in requested and sample.task == "task2" and sample.question_type == "choice"
    ]
    return selected[:limit] if limit else selected


def attach_llm_call_stats(report: Dict[str, Any], client: OpenRouterVLM) -> Dict[str, Any]:
    report["llm_calls"] = client.call_stats()
    return report


def attach_report_metadata(
    report: Dict[str, Any], *, skill_bank_version: Optional[str] = None,
    skill_builder_id: Optional[str] = None,
) -> Dict[str, Any]:
    report["aha_version"] = AHA_VERSION
    report["ccea_version"] = CCEA_VERSION
    if skill_bank_version is not None:
        report["skill_bank_version"] = skill_bank_version
    if skill_builder_id is not None:
        report["skill_builder_id"] = skill_builder_id
    return report


def has_candidate_disagreement(cards: Dict[str, SourceHypothesis]) -> bool:
    return len({card.locked_answer for card in cards.values() if card.locked_answer}) >= 2


def _alignment_prompt_payload(aligned: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "query_mode": aligned["query_mode"].value,
        "query_mode_reason": aligned.get("query_mode_reason", ""),
        "arguments": [asdict(row) for row in aligned.get("arguments", [])],
        "alignments": aligned.get("alignments", {}),
    }


def _alignment_content_payload(aligned: Dict[str, Any]) -> Dict[str, Any]:
    payload = _alignment_prompt_payload(aligned)
    payload.pop("query_mode_reason", None)
    return payload


def _load_signatures(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    output = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id = str(row.get("sample_id") or "")
        raw_signature = row.get("visual_signature") or row.get("signature") or {key: value for key, value in row.items() if key != "sample_id"}
        signature = {
            key: raw_signature.get(key)
            for key in INFERENCE_SIGNATURE_FIELDS
            if key in raw_signature
        } if isinstance(raw_signature, dict) else {}
        if sample_id:
            output[sample_id] = signature
    return output


def _save_signatures(path: Path, signatures: Dict[str, Dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps({"sample_id": key, "visual_signature": value}, ensure_ascii=False) + "\n" for key, value in signatures.items()))


def _ensure_signatures(
    samples: Sequence[ProblemInstance], signatures: Dict[str, Dict[str, Any]], client: OpenRouterVLM,
    config: AHAConfig, *, cache_path: Path,
) -> None:
    for sample in samples:
        if INFERENCE_SIGNATURE_FIELDS.issubset(signatures.get(sample.sample_id, {})):
            continue
        prompt = prompts.visual_signature(sample.question, sample.options)
        response = client.json(prompt=prompt, repair_prompt=prompts.compact_retry(prompt), system=prompts.SYSTEM_SIGNATURE, image_paths=[sample.image_path], max_tokens=config.token_budgets.gate, required_keys=INFERENCE_SIGNATURE_FIELDS)
        signatures[sample.sample_id] = {
            key: response.payload.get(key) for key in INFERENCE_SIGNATURE_FIELDS
        }
        _save_signatures(cache_path, signatures)


def _raw_gate(client: OpenRouterVLM, sample: ProblemInstance, exemplar: Optional[ProblemInstance], case: Optional[Dict[str, Any]], config: AHAConfig):
    if exemplar is None or case is None:
        return filter_visual_case({}, {"transfer_decision":"fallback", "same_question_intent":"no", "same_visual_pattern":"no", "same_option_semantics":"no"}), {"reason":"no_case"}
    prompt = prompts.raw_transfer_audit(sample.question, sample.options, case)
    response = client.json(prompt=prompt, repair_prompt=prompts.compact_retry(prompt), system=prompts.SYSTEM_GATE, image_paths=[sample.image_path, exemplar.image_path], max_tokens=config.token_budgets.gate, required_keys={"same_question_intent", "same_visual_pattern", "same_option_semantics", "transfer_decision"})
    return filter_visual_case(case, response.payload), response.payload


def _skill_gate(client: OpenRouterVLM, sample: ProblemInstance, signature: Dict[str, Any], bank: Dict[str, Any], config: AHAConfig):
    retrieved = retrieve_skill_cards(
        bank, signature, top_k=config.skill_retrieval_top_k,
        question=sample.question, options=sample.options,
    )
    if not retrieved:
        return [], [], [], []
    prompt = prompts.skill_gate(sample.question, sample.options, signature, retrieved)
    response = client.json(prompt=prompt, repair_prompt=prompts.compact_retry(prompt), system=prompts.SYSTEM_GATE, image_paths=[sample.image_path], max_tokens=config.token_budgets.gate, required_keys={"gate_results"})
    audits = parse_skill_gate_audits(response.payload, retrieved)
    admitted_audits = select_skills_with_forced(audits, limit=config.max_admitted_skills)
    admitted_ids = {row.skill_id for row in admitted_audits}
    admitted_cards = prepare_admitted_skill_cards(retrieved, admitted_audits, signature)
    rejected = [row for row in audits if row.skill_id not in admitted_ids]
    return admitted_cards, admitted_audits, rejected, retrieved


def _run_adjudication(client: OpenRouterVLM, sample: ProblemInstance, cards: Dict[str, SourceHypothesis], config: AHAConfig):
    proposed = {card.locked_answer for card in cards.values() if card.locked_answer}
    options = _options_map(sample)
    clause_answers = set(proposed & {"A", "B", "C", "D"})
    if "E" in proposed:
        clause_answers.update({"A", "B", "C", "D"})
    clause_diagnostics: List[Any] = []
    clauses = parse_program_option_clauses(
        options, proposed_answers=clause_answers, diagnostics=clause_diagnostics,
    )
    atomic = normalize_atomic_observations(cards)
    verify_prompt = prompts.verify_observations(sample.question, sample.options, atomic)
    verify_response = client.json(prompt=verify_prompt, repair_prompt=prompts.compact_retry(verify_prompt), system=prompts.SYSTEM_CCEA, image_paths=[sample.image_path], max_tokens=config.token_budgets.observation_verification, required_keys={"verification"})
    verified = verify_atomic_observations(atomic, verify_response.payload)
    diagnostics = {
        "alignment_retry_count": 0,
        "primary_alignment_parse_failure_count": 0,
        "alignment_finish_reason": None,
        "alignment_audit_used": False,
        "alignment_audit_changed": False,
        "alignment_audit_parse_failure_count": 0,
        "contrastive_parse_failure_count": 0,
        "forced_choice_parse_failure_count": 0,
        "infrastructure_failure": False,
    }
    primary_alignment: Dict[str, Any] = {
        "query_mode": None, "query_mode_reason": "",
        "arguments": [], "alignments": {},
    }
    alignment_audit: Optional[Dict[str, Any]] = None
    final_alignment = primary_alignment
    bundles: Dict[str, Any] = {}
    forced_choice: Optional[Dict[str, Any]] = None
    try:
        alignment_response = client.json(
            prompt=prompts.alignment(sample.question, sample.options, proposed, clauses, verified),
            repair_prompt=prompts.alignment(sample.question, sample.options, proposed, clauses, verified, compact=True),
            system=prompts.SYSTEM_CCEA, image_paths=[sample.image_path], max_tokens=config.token_budgets.alignment,
            required_keys={"query_mode", "arguments", "alignments"},
        )
        diagnostics["alignment_retry_count"] = int(alignment_response.retried)
        diagnostics["alignment_finish_reason"] = alignment_response.finish_reason
        verified_ids = {
            row.observation_id for row in verified if row.status.value == "VERIFIED"
        }
        primary_alignment = align_evidence_to_answers(
            alignment_response.payload,
            clauses=clauses,
            verified_observation_ids=verified_ids,
        )
        final_alignment = primary_alignment
        if has_candidate_disagreement(cards):
            diagnostics["alignment_audit_used"] = True
            try:
                audit_prompt = prompts.alignment_audit(
                    sample.question, sample.options, proposed, clauses, verified,
                    _alignment_prompt_payload(primary_alignment),
                )
                audit_response = client.json(
                    prompt=audit_prompt,
                    repair_prompt=prompts.compact_retry(audit_prompt),
                    system=prompts.SYSTEM_CCEA,
                    image_paths=[sample.image_path],
                    max_tokens=config.token_budgets.alignment,
                    required_keys={
                        "query_mode", "arguments", "alignments",
                        "audit_changed", "audit_reason",
                    },
                )
                alignment_audit = align_evidence_to_answers(
                    audit_response.payload,
                    clauses=clauses,
                    verified_observation_ids=verified_ids,
                )
                diagnostics["alignment_audit_changed"] = (
                    _alignment_content_payload(alignment_audit)
                    != _alignment_content_payload(primary_alignment)
                )
                final_alignment = alignment_audit
            except (JsonResponseError, ValueError) as exc:
                diagnostics["alignment_audit_parse_failure_count"] = 1
                diagnostics["alignment_audit_error"] = str(exc)
        semantics = QuestionSemantics(
            final_alignment["query_mode"],
            "alignment_audit_vlm" if alignment_audit is not None else "primary_alignment_vlm",
        )
        bundles = build_answer_bundles(
            proposed, clauses, final_alignment["alignments"], semantics=semantics,
        )
        decision = select_by_evidence(bundles, proposed_answers=proposed)
    except (JsonResponseError, ValueError) as exc:
        diagnostics["primary_alignment_parse_failure_count"] = 1
        diagnostics["primary_alignment_error"] = str(exc)
        diagnostics["infrastructure_failure"] = True
        decision = CCEADecision(
            DecisionStatus.UNRESOLVED, None, DecisionStatus.UNRESOLVED,
            tied_answers=sorted(proposed & {"A", "B", "C", "D"}),
        )
    if decision.diagnostics.get("needs_contrastive"):
        try:
            tie_prompt = prompts.contrastive(
                sample.question, sample.options, decision.tied_answers,
                clauses, forced=False,
            )
            tie = client.json(
                prompt=tie_prompt,
                repair_prompt=prompts.compact_retry(tie_prompt),
                system=prompts.SYSTEM_CCEA,
                image_paths=[sample.image_path],
                max_tokens=config.token_budgets.contrastive,
                required_keys={"winner", "verification"},
            )
            decision = run_contrastive_tie(decision, tie.payload)
        except (JsonResponseError, ValueError) as exc:
            diagnostics["contrastive_parse_failure_count"] = 1
            diagnostics["contrastive_error"] = str(exc)
    if (
        decision.status is DecisionStatus.UNRESOLVED
        and decision.tied_answers
        and not diagnostics["primary_alignment_parse_failure_count"]
    ):
        try:
            forced_prompt = prompts.forced_choice(
                sample.question, sample.options, decision.tied_answers, clauses,
                verified, _alignment_prompt_payload(final_alignment), bundles,
            )
            forced_response = client.json(
                prompt=forced_prompt,
                repair_prompt=prompts.compact_retry(forced_prompt),
                system=prompts.SYSTEM_CCEA,
                image_paths=[sample.image_path],
                max_tokens=config.token_budgets.contrastive,
                required_keys={"winner", "observation", "reason"},
            )
            forced_choice = forced_response.payload
            decision = run_forced_choice(decision, forced_choice)
            if decision.status is DecisionStatus.UNRESOLVED:
                diagnostics["forced_choice_parse_failure_count"] = 1
                diagnostics["forced_choice_error"] = "winner outside tied answers"
                diagnostics["infrastructure_failure"] = True
        except (JsonResponseError, ValueError) as exc:
            diagnostics["forced_choice_parse_failure_count"] = 1
            diagnostics["forced_choice_error"] = str(exc)
            diagnostics["infrastructure_failure"] = True
    return decision, {
        "atomic_observations": atomic,
        "verified_observations": verified,
        "clauses": clauses,
        "clause_diagnostics": clause_diagnostics,
        "primary_alignment": primary_alignment,
        "alignment_audit": alignment_audit,
        "final_alignment": final_alignment,
        "query_mode": final_alignment.get("query_mode"),
        "bundles": bundles,
        "forced_choice": forced_choice,
        "diagnostics": diagnostics,
    }


def run(paths: RunPaths, limits: RunLimits, config: AHAConfig) -> Dict[str, Any]:
    paths.out.parent.mkdir(parents=True, exist_ok=True)
    all_samples = load_manifest(paths.manifest)
    train = filter_samples(all_samples, split="train", task="task2", question_type="choice")[:limits.train]
    evaluation = select_evaluation_samples(
        all_samples, splits=limits.eval_splits, limit=limits.eval
    )
    client = OpenRouterVLM(model=config.model, image_root=paths.image_root)
    signatures = _load_signatures(paths.signature_cache)
    _ensure_signatures(train + evaluation, signatures, client, config, cache_path=paths.signature_cache)
    _save_signatures(paths.signature_cache, signatures)
    bank_artifact = SkillBankArtifact.from_payload(json.loads(paths.bank_in.read_text()))
    bank = bank_artifact.to_payload()
    paths.bank_out.write_text(json.dumps(bank, ensure_ascii=False, indent=2) + "\n")
    paths.trace_out.write_text("")
    results: List[AHAResult] = []
    for index, sample in enumerate(evaluation, 1):
        print(f"[eval] {index}/{len(evaluation)} {sample.sample_id}", flush=True)
        exemplar, raw_case = retrieve_visual_case(sample, train, signatures)
        filtered_case, raw_audit = _raw_gate(client, sample, exemplar, raw_case, config)
        admitted_cards, admitted_audits, rejected_audits, retrieved_skills = _skill_gate(client, sample, signatures.get(sample.sample_id, {}), bank, config)
        hypotheses = {
            "baseline": request_baseline(client, sample, max_tokens=config.token_budgets.candidate),
            "raw": request_raw(client, sample, exemplar, filtered_case, max_tokens=config.token_budgets.candidate),
            "skill": request_skill(client, sample, admitted_cards, admitted_audits, max_tokens=config.token_budgets.candidate),
        }
        decision, adjudication = _run_adjudication(client, sample, hypotheses, config)
        option_map = _options_map(sample)
        bank_types = Counter(
            str(row.get("metadata", {}).get("skill_kind") or row.get("skill_kind") or "UNKNOWN")
            for row in bank.get("skills", [])
            if isinstance(row, dict)
        )
        result = AHAResult(
            sample_id=sample.sample_id,
            gold_answer=str(sample.answer).upper(),
            hypotheses=hypotheses,
            decision=decision,
            admission={
            "raw_transfer_audit": raw_audit,
            "raw_transfer_used": filtered_case.raw_transfer_used,
            "question_intent": infer_question_intent(sample.question, sample.options),
            "gold_option_text": option_map.get(str(sample.answer).upper(), ""),
            "admitted_skill_ids": [row.skill_id for row in admitted_audits],
            "skill_admissions": [asdict(row) for row in admitted_audits],
            "rejected_skill_audits": [asdict(row) for row in rejected_audits],
            "retrieved_skill_ids": [str(row.get("skill_id") or "") for row in retrieved_skills],
            "retrieved_skill_types": [str(row.get("skill_kind") or "") for row in retrieved_skills],
            "admitted_skill_types": [row.skill_kind.value for row in admitted_audits],
            "retrieved_decision_skill_ids": [
                str(row.get("skill_id") or "") for row in retrieved_skills
                if row.get("skill_kind") == "DECISION_PROGRAM"
            ],
            "admitted_primitive_skill_ids": [
                row.skill_id for row in admitted_audits
                if row.skill_kind.value == "VISUAL_PRIMITIVE"
            ],
            "duplicate_skill_id_count": duplicate_skill_id_count(bank.get("skills", [])),
                "bank_type_distribution": dict(bank_types),
            },
            adjudication=adjudication,
        )
        results.append(result)
        append_result_trace(paths.trace_out, result)
        partial = attach_report_metadata(
            attach_llm_call_stats(summarize_results(results), client),
            skill_bank_version=bank_artifact.builder_version,
            skill_builder_id=bank_artifact.builder_id,
        )
        paths.out.with_suffix(".partial.json").write_text(json.dumps(partial, ensure_ascii=False, indent=2, default=str) + "\n")
    report = attach_report_metadata(
        attach_llm_call_stats(summarize_results(results), client),
        skill_bank_version=bank_artifact.builder_version,
        skill_builder_id=bank_artifact.builder_id,
    )
    report["config"] = {
        "model": config.model,
        "token_budgets": config.token_budgets.__dict__,
        "train_limit": limits.train,
        "eval_limit": limits.eval,
        "eval_splits": list(limits.eval_splits),
    }
    paths.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n")
    return report
