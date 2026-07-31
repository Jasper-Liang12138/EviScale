from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List

from .contracts import FilteredVisualCase, SkillAdmissionAudit

SYSTEM_BASELINE = "You are a PCB visual question-answering candidate. Inspect the current image and return only JSON."
SYSTEM_RAW = "You are a PCB visual case-transfer candidate. Historical cases are optional evidence, not answer keys. Return only JSON."
SYSTEM_SKILL = "You are a PCB generalized visual-skill candidate. Use only admitted skills and current-image evidence. Return only JSON."
SYSTEM_GATE = "You are a PCB external-memory safety gate. Audit applicability without answering the question. Return only JSON."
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
    admitted = [{"skill_id": row.skill_id, "admission_mode": row.admission_mode.value, "original_gate_decision": row.gate_decision.value, "matched_visual_fields": row.matched_visual_fields} for row in audits]
    return f"[Question]\n{question}\n[Options]\n{options_text(options)}\n[Admitted Skills]\n{json.dumps(cards, ensure_ascii=False)}\n[Admitted Audits]\n{json.dumps(admitted, ensure_ascii=False)}\nUse one to three admitted skills as reusable procedures. Re-observe the CURRENT image and compare only current options. Skills are not evidence or inherited answers. Choose A, B, C, or D; E and null are forbidden. Every skill_uses item must name an admitted skill, include current-image observed_fields and operation_result, and map to the final answer. Return exactly: {{\"answer\":\"A|B|C|D\",\"skill_uses\":[{{\"skill_id\":\"...\",\"observed_fields\":[\"pin_count\"],\"operation_result\":\"...\",\"intermediate_concept\":\"...\",\"mapped_option\":\"A|B|C|D\"}}],\"observations\":[],\"claims\":[],\"reason\":\"...\"}}."

def skill_candidate_repair(question: str, options: Iterable[Any], cards: List[Dict[str, Any]], initial_payload: Dict[str, Any]) -> str:
    return f"[Question]\n{question}\n[Options]\n{options_text(options)}\n[Admitted Skills]\n{json.dumps(cards, ensure_ascii=False)}\n[Invalid Initial Skill Candidate]\n{json.dumps(initial_payload, ensure_ascii=False)}\nRepair once using current-image evidence. Choose only A-D. skill_uses may reference only admitted skills; every use needs observed_fields, a non-empty operation_result, and mapped_option equal to answer. Return exactly: {{\"answer\":\"A|B|C|D\",\"skill_uses\":[{{\"skill_id\":\"...\",\"observed_fields\":[],\"operation_result\":\"...\",\"intermediate_concept\":\"...\",\"mapped_option\":\"A|B|C|D\"}}],\"observations\":[],\"claims\":[],\"reason\":\"...\"}}."
