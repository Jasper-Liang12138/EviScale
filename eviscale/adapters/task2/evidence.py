from __future__ import annotations

from typing import Any, Mapping, Sequence

from eviscale.contracts import CandidateExpression, InferenceInput


SIGNATURE_FIELDS = frozenset(
    {
        "package_shape",
        "pin_count",
        "pin_layout",
        "orientation",
        "component_form_factor",
        "salient_features",
        "relational_structure",
        "routing_pattern",
    }
)

EVIDENCE_DIMENSIONS = (
    "package_shape",
    "pin_count",
    "pin_layout",
    "orientation",
    "component_form_factor",
    "salient_features",
    "relational_structure",
    "routing_pattern",
    "label",
)


class Task2EvidencePolicy:
    signature_fields = SIGNATURE_FIELDS
    evidence_dimensions = EVIDENCE_DIMENSIONS
    domain_context = "PCB component appearance, package, labels, and routing"

    def assess(
        self,
        query: InferenceInput,
        candidates: Sequence[CandidateExpression],
    ) -> Mapping[str, Any]:
        return {
            "sample_id": query.sample_id,
            "signature_fields": sorted(self.signature_fields),
            "evidence_dimensions": list(self.evidence_dimensions),
            "candidate_ids": [
                candidate.answer.answer_id
                for candidate in candidates
                if candidate.answer is not None
            ],
        }
