"""Task2 domain context and schema fragments.

Core source-fairness and candidate-lock instructions belong to
``eviscale.prompting`` rather than this task adapter.
"""

DOMAIN_NAME = "PCB-Bench Task2 component and routing visual reasoning"

VISUAL_SIGNATURE_SCHEMA = {
    "package_shape": "string",
    "pin_count": "string",
    "pin_layout": "string",
    "orientation": "string",
    "component_form_factor": "string",
    "salient_features": "array",
    "relational_structure": "string",
    "routing_pattern": "string",
}

EVIDENCE_RUBRIC = (
    "Use only currently visible package, pin, label, relation, and routing evidence."
)

ANSWER_SCHEMA = "A|B|C|D|E"


def skill_gate_prompt(question, options, signature, cards, audit_feedback=None):
    import json

    payload = {
        "question": question,
        "options": list(options),
        "current_signature": signature,
        "candidate_skills": cards,
        "audit_feedback": dict(audit_feedback or {}),
    }
    return (
        f"{json.dumps(payload, ensure_ascii=False)}\n"
        "Audit every input skill_id without answering. Return exactly one object: "
        "{\"gate_results\":[{\"skill_id\":\"...\","
        "\"gate_decision\":\"APPLICABLE|UNCERTAIN|REJECT\","
        "\"failure_boundary_status\":\"CLEAR|TRIGGERED|UNKNOWN\","
        "\"visual_pattern_match\":\"yes|partial|no\","
        "\"matched_visual_fields\":[],\"missing_required_fields\":[],"
        "\"violated_failure_boundaries\":[],"
        "\"question_relevance\":\"yes|partial|no\","
        "\"required_evidence_present\":\"yes|partial|no\","
        "\"option_mapping_possible\":\"yes|partial|no\","
        "\"gate_reason\":\"...\"}]}"
    )


def raw_transfer_audit_prompt(question, options, case, audit_feedback=None):
    import json

    payload = {
        "current_question": question,
        "current_options": list(options),
        "historical_case": case,
        "audit_feedback": dict(audit_feedback or {}),
    }
    return (
        "Image 1 is CURRENT. Image 2 is HISTORICAL.\n"
        f"{json.dumps(payload, ensure_ascii=False)}\n"
        "Audit transferability without answering. Return exactly: "
        "{\"same_question_intent\":\"yes|partial|no\","
        "\"same_visual_pattern\":\"yes|partial|no\","
        "\"same_option_semantics\":\"yes|partial|no\","
        "\"transfer_decision\":\"use|fallback\",\"reason\":\"...\"}"
    )
