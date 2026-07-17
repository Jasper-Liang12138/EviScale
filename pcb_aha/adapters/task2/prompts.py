"""Task2 domain context and schema fragments.

Core source-fairness and candidate-lock instructions belong to
``pcb_aha.prompting`` rather than this task adapter.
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
