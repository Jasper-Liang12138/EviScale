from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Mapping

from pcb_aha.contracts import AtomicObservation, SourceHypothesis, OptionClause
from .contracts import FilteredVisualCase, SkillAdmissionAudit

SYSTEM_BASELINE = "You are a PCB visual question-answering candidate. Inspect the current image and return only JSON."
SYSTEM_RAW = "You are a PCB visual case-transfer candidate. Historical cases are optional evidence, not answer keys. Return only JSON."
SYSTEM_SKILL = "You are a PCB generalized visual-skill candidate. Use only admitted skills and current-image evidence. Return only JSON."
SYSTEM_GATE = "You are a PCB external-memory safety gate. Audit applicability without answering the question. Return only JSON."
SYSTEM_CCEA = "You are a source-fair PCB evidence verifier. Verify current-image evidence without source weights or answer rewriting. Return only JSON."
SYSTEM_SIGNATURE = "Extract a compact visual signature for retrieval. Do not answer the question. Return only JSON."

def compact_retry(original: str) -> str:
    return original + "\nRETRY: Return exactly one compact JSON object. No markdown, explanation, duplicate object, or trailing text."

def options_text(options: Iterable[Any]) -> str:
    return "\n".join(f"{key}. {value}" for key, value in options)

def visual_signature(question: str, options: Iterable[Any]) -> str:
    return f"[Question]\n{question}\n[Options]\n{options_text(options)}\nExtract only label-free current-image retrieval fields. Use unknown when not visible. Return exactly: {{\"package_shape\":\"...\",\"pin_count\":\"...\",\"pin_layout\":\"...\",\"orientation\":\"...\",\"component_form_factor\":\"...\",\"salient_features\":[],\"relational_structure\":\"...\",\"routing_pattern\":\"...\"}}"

def training_skill_signature(question: str, options: Iterable[Any], correct_answer: str) -> str:
    option_map = {str(key).upper(): str(value) for key, value in options}
    target = option_map.get(str(correct_answer).upper(), "")
    return f"[Question]\n{question}\n[Options]\n{options_text(option_map.items())}\n[Correct Option Text]\n{target}\nInspect the TRAIN image and extract reusable fields. target_concept and target_application must normalize the correct option text without using its letter. Use unknown when not applicable. Return exactly: {{\"package_shape\":\"...\",\"pin_count\":\"...\",\"pin_layout\":\"...\",\"orientation\":\"...\",\"labels\":[],\"component_form_factor\":\"...\",\"salient_features\":[],\"relational_structure\":\"...\",\"routing_pattern\":\"...\",\"target_concept\":\"...\",\"target_application\":\"...\"}}"

def raw_transfer_audit(question: str, options: Iterable[Any], case: Dict[str, Any]) -> str:
    return f"Image 1 is CURRENT. Image 2 is HISTORICAL.\n[Current Question]\n{question}\n[Current Options]\n{options_text(options)}\n[Historical Case]\n{json.dumps(case, ensure_ascii=False)}\nAudit without answering. Return exactly: {{\"same_question_intent\":\"yes|partial|no\",\"same_visual_pattern\":\"yes|partial|no\",\"same_option_semantics\":\"yes|partial|no\",\"transfer_decision\":\"use|fallback\",\"reason\":\"...\"}}"

def skill_gate(question: str, options: Iterable[Any], signature: Dict[str, Any], cards: List[Dict[str, Any]]) -> str:
    return f"[Question]\n{question}\n[Options]\n{options_text(options)}\n[Current Signature]\n{json.dumps(signature, ensure_ascii=False)}\n[Candidate Skills]\n{json.dumps(cards, ensure_ascii=False)}\nAudit every input skill_id without answering. Return exactly one object: {{\"gate_results\":[{{\"skill_id\":\"...\",\"gate_decision\":\"APPLICABLE|UNCERTAIN|REJECT\",\"failure_boundary_status\":\"CLEAR|TRIGGERED|UNKNOWN\",\"visual_pattern_match\":\"yes|partial|no\",\"matched_visual_fields\":[],\"missing_required_fields\":[],\"violated_failure_boundaries\":[],\"question_relevance\":\"yes|partial|no\",\"required_evidence_present\":\"yes|partial|no\",\"option_mapping_possible\":\"yes|partial|no\",\"gate_reason\":\"...\"}}]}}"

def baseline_candidate(question: str, options: Iterable[Any]) -> str:
    return f"[Question]\n{question}\n[Options]\n{options_text(options)}\nInspect the CURRENT image. E requires positive ruleout of A-D. Return exactly: {{\"source\":\"baseline\",\"answer\":\"A|B|C|D|E\",\"observations\":[{{\"id\":\"O1\",\"text\":\"...\",\"dimension\":\"...\"}}],\"claims\":[{{\"id\":\"C1\",\"text\":\"...\",\"supports\":[\"O1\"]}}],\"positive_ruleout_links\":[],\"reason\":\"...\"}}. At most 4 observations and 3 claims."

def raw_candidate(question: str, options: Iterable[Any], case: FilteredVisualCase) -> str:
    return f"Image 1 is CURRENT. Image 2 is historical.\n[Question]\n{question}\n[Options]\n{options_text(options)}\n[Filtered Visual Case]\n{json.dumps(case.__dict__, ensure_ascii=False)}\nHistorical facts never prove current-image facts. If raw_transfer_used=false, do not use or infer the historical answer. Return exactly: {{\"source\":\"raw\",\"answer\":\"A|B|C|D|E\",\"observations\":[{{\"id\":\"O1\",\"text\":\"...\",\"dimension\":\"...\"}}],\"claims\":[{{\"id\":\"C1\",\"text\":\"...\",\"supports\":[\"O1\"]}}],\"positive_ruleout_links\":[],\"reason\":\"...\",\"provenance\":{{\"raw_transfer_used\":{str(case.raw_transfer_used).lower()}}}}}."

def skill_candidate(question: str, options: Iterable[Any], cards: List[Dict[str, Any]], audits: List[SkillAdmissionAudit]) -> str:
    admitted = [{"skill_id": row.skill_id, "admission_mode": row.admission_mode.value, "original_gate_decision": row.gate_decision.value, "matched_visual_fields": row.matched_visual_fields, "missing_required_fields": row.missing_required_fields, "violated_failure_boundaries": row.violated_failure_boundaries} for row in audits]
    return f"[Question]\n{question}\n[Options]\n{options_text(options)}\n[Admitted Skills]\n{json.dumps(cards, ensure_ascii=False)}\n[Admitted Audits]\n{json.dumps(admitted, ensure_ascii=False)}\nUse exactly one admitted DECISION_PROGRAM to compare the current A-D option concepts, assisted by at most two admitted VISUAL_PRIMITIVE procedures. Re-observe the current image. Skills are procedures, not evidence or inherited answers. FORCED admission does not make a stored identity or application true. You must choose A, B, C, or D; E and null are forbidden. Every skill_uses item must name an admitted skill, record current-image fields and operation result, and map to the final answer. At least one Decision Program use must contain a non-empty intermediate_concept. Return exactly: {{\"answer\":\"A|B|C|D\",\"skill_uses\":[{{\"skill_id\":\"...\",\"observed_fields\":[\"pin_count\"],\"operation_result\":\"...\",\"intermediate_concept\":\"...\",\"mapped_option\":\"A|B|C|D\"}}],\"observations\":[{{\"id\":\"O1\",\"text\":\"...\",\"dimension\":\"...\"}}],\"claims\":[{{\"id\":\"C1\",\"text\":\"...\",\"supports\":[\"O1\"]}}],\"reason\":\"...\"}}."

def skill_candidate_repair(question: str, options: Iterable[Any], cards: List[Dict[str, Any]], initial_payload: Dict[str, Any]) -> str:
    return f"[Question]\n{question}\n[Options]\n{options_text(options)}\n[Admitted Skills]\n{json.dumps(cards, ensure_ascii=False)}\n[Invalid Initial Skill Candidate]\n{json.dumps(initial_payload, ensure_ascii=False)}\nRepair once using current-image evidence. Choose only A-D. Include at least one admitted DECISION_PROGRAM in skill_uses, a non-empty intermediate_concept for that Decision Program, operation results from the current image, and mapped_option equal to answer. Return exactly: {{\"answer\":\"A|B|C|D\",\"skill_uses\":[{{\"skill_id\":\"...\",\"observed_fields\":[],\"operation_result\":\"...\",\"intermediate_concept\":\"...\",\"mapped_option\":\"A|B|C|D\"}}],\"observations\":[],\"claims\":[],\"reason\":\"...\"}}."

def normalize_observations(cards: Mapping[str, SourceHypothesis]) -> str:
    payload = {
        source: {"locked_answer": card.locked_answer, "observations": card.observations}
        for source, card in cards.items()
    }
    return f"[Candidate Observations]\n{json.dumps(payload, ensure_ascii=False)}\nMerge semantic duplicates into atomic_observations. Each row: id, text, dimension, proposed_by. Do not validate and do not answer. Historical facts and skill rules are not observations."

def verify_observations(question: str, options: Iterable[Any], observations: List[AtomicObservation]) -> str:
    payload = [{"id": row.observation_id, "text": row.text} for row in observations]
    return f"[Question]\n{question}\n[Options]\n{options_text(options)}\n[Atomic Observations]\n{json.dumps(payload, ensure_ascii=False)}\nInspect only the CURRENT image. Do not evaluate answers. Return exactly: {{\"verification\":[{{\"id\":\"AO1\",\"status\":\"VERIFIED|REFUTED|UNKNOWN\",\"visible_evidence\":\"...\"}}]}}"

def alignment(question: str, options: Iterable[Any], proposed_answers: Iterable[str], clauses: Mapping[str, List[OptionClause]], verified: List[AtomicObservation], *, compact: bool = False) -> str:
    answers = sorted(set(proposed_answers))
    clause_payload = {
        answer: [
            {"id": row.clause_id, "text": row.text, "logic": row.logic.value}
            for row in rows
        ]
        for answer, rows in clauses.items()
    }
    evidence = [{"id": row.observation_id, "text": row.text, "dimension": row.dimension} for row in verified if row.status.value == "VERIFIED"]
    reason_rule = "omit reasons" if compact else "reasons must be one short sentence"
    alignment_schema = {
        answer: {
            row.clause_id: {
                "status": "SUPPORTS|REFUTES|NEI",
                "argument_ids": ["ARG1"],
            }
            for row in clauses.get(answer, [])
        }
        for answer, rows in clauses.items()
    }
    output_schema: Dict[str, Any] = {
        "query_mode": "SELECT_TRUE|SELECT_FALSE",
        "query_mode_reason": "brief reason",
        "arguments": [
            {
                "id": "ARG1",
                "observation_ids": ["AO1"],
                "dimension": "pin_layout",
                "answer": next((answer for answer in answers if answer != "E"), "A"),
                "clause_id": next(
                    (
                        row.clause_id
                        for answer in answers
                        if answer != "E"
                        for row in clauses.get(answer, [])
                    ),
                    "A_CL1",
                ),
                "short_claim": "brief visual claim",
            }
        ],
        "alignments": alignment_schema,
    }
    return f"[Question]\n{question}\n[Options]\n{options_text(options)}\n[Locked Proposed Answers]\n{json.dumps(answers)}\n[Program Clauses]\n{json.dumps(clause_payload, ensure_ascii=False)}\n[Verified Evidence]\n{json.dumps(evidence, ensure_ascii=False)}\nFirst identify whether the question asks to select a true description or a false/incorrect description. Do not choose an answer. Then align evidence to every listed clause, including A-D clauses supplied only for validating E. Return exactly one JSON object matching this top-level schema:\n{json.dumps(output_schema, ensure_ascii=False, indent=2)}\nKeep query_mode, arguments, and alignments even when arguments are empty. Use only verified observation ids and program clause ids. At most 2 independent arguments per clause. {reason_rule}. Never output a winner or add top-level keys."

def contrastive(question: str, options: Iterable[Any], tied_answers: List[str], clauses: Mapping[str, List[OptionClause]], *, forced: bool) -> str:
    task = "force one visual choice" if forced else "choose only when discriminative visual evidence is decisive"
    payload = {answer: [row.text for row in clauses.get(answer, [])] for answer in tied_answers}
    return f"[Question]\n{question}\n[Options]\n{options_text(options)}\n[Tied Answers]\n{json.dumps(tied_answers)}\n[Discriminative Clauses]\n{json.dumps(payload, ensure_ascii=False)}\nInspect the CURRENT image and {task}. winner must be one tied answer or null. Return winner, verification, observation, reason. Do not use source identity or alphabetical order."

def alignment_audit(
    question: str, options: Iterable[Any], proposed_answers: Iterable[str],
    clauses: Mapping[str, List[OptionClause]], verified: List[AtomicObservation],
    primary_alignment: Mapping[str, Any],
) -> str:
    answers = sorted(set(proposed_answers))
    clause_payload = {answer: [{"id": row.clause_id, "text": row.text, "logic": row.logic.value} for row in rows] for answer, rows in clauses.items()}
    evidence = [{"id": row.observation_id, "text": row.text, "dimension": row.dimension} for row in verified if row.status.value == "VERIFIED"]
    alignment_schema = {
        answer: {
            row.clause_id: {"status": "SUPPORTS|REFUTES|NEI", "argument_ids": ["R1"]}
            for row in rows
        }
        for answer, rows in clauses.items()
    }
    schema = {
        "query_mode": "SELECT_TRUE|SELECT_FALSE",
        "query_mode_reason": "brief reason",
        "arguments": [{
            "id": "R1", "observation_ids": ["AO1"], "dimension": "pin_count",
            "answer": next(iter(clauses), "A"),
            "clause_id": next((row.clause_id for rows in clauses.values() for row in rows), "A_CL1"),
            "short_claim": "brief current-image claim",
        }],
        "alignments": alignment_schema,
        "audit_changed": True,
        "audit_reason": "brief reason",
    }
    return f"[Question]\n{question}\n[Options]\n{options_text(options)}\n[Locked Proposed Answers]\n{json.dumps(answers)}\n[Program Clauses]\n{json.dumps(clause_payload, ensure_ascii=False)}\n[Verified Evidence]\n{json.dumps(evidence, ensure_ascii=False)}\n[Primary Alignment]\n{json.dumps(primary_alignment, ensure_ascii=False)}\nIndependently audit the complete primary alignment. Check that every short_claim is actually entailed by its cited evidence and that SUPPORTS/REFUTES/NEI is correct for every competing clause. Re-evaluate query_mode from the question and options. Return a complete replacement alignment, not a patch. Do not choose an answer, use source identity, or introduce an answer, observation id, or clause id not listed above. Every non-NEI row must cite listed VERIFIED evidence through an argument. Return exactly one object matching:\n{json.dumps(schema, ensure_ascii=False, indent=2)}"


def forced_choice(
    question: str, options: Iterable[Any], answers: List[str],
    clauses: Mapping[str, List[OptionClause]], verified: List[AtomicObservation],
    final_alignment: Mapping[str, Any], bundles: Mapping[str, Any],
) -> str:
    evidence = [{"id": row.observation_id, "text": row.text, "dimension": row.dimension} for row in verified if row.status.value == "VERIFIED"]
    clause_payload = {answer: [row.text for row in clauses.get(answer, [])] for answer in answers}
    bundle_payload = {
        answer: {
            "status": getattr(bundle.status, "value", bundle.status),
            "argument_ids": list(bundle.argument_ids),
        }
        for answer, bundle in bundles.items()
        if answer in answers
    }
    return f"[Question]\n{question}\n[Options]\n{options_text(options)}\n[Tied Answers]\n{json.dumps(answers)}\n[Clauses]\n{json.dumps(clause_payload, ensure_ascii=False)}\n[Verified Evidence]\n{json.dumps(evidence, ensure_ascii=False)}\n[Final Alignment]\n{json.dumps(final_alignment, ensure_ascii=False)}\n[Formal Bundles]\n{json.dumps(bundle_payload, ensure_ascii=False)}\nEvidence arbitration and contrastive verification could not distinguish the tied answers. Perform one source-blind forced visual comparison. You must choose exactly one tied answer. Do not use source identity, answer order, historical accuracy, or unstated evidence. Return exactly {{\"winner\":\"A\",\"observation\":\"...\",\"reason\":\"...\"}}."
