from __future__ import annotations

from typing import Any, Mapping, Sequence

from pcb_aha.contracts import AdmissionResult, ExperienceRecord, InferenceInput
from pcb_aha.ports import AdmissionPolicy


def run_experience_admission(
    query: InferenceInput,
    *,
    policy: AdmissionPolicy,
    raw_experiences: Sequence[ExperienceRecord] = (),
    skill_records: Sequence[Mapping[str, Any]] = (),
) -> AdmissionResult:
    """Run task-owned admission without exposing rejected material downstream."""
    inference_admission = getattr(policy, "admit_for_inference", None)
    admitted_raw = list(
        inference_admission(query, raw_experiences)
        if callable(inference_admission)
        else policy.admit(query, raw_experiences)
    )
    admit_skills = getattr(policy, "admit_skills", None)
    skill_result = (
        admit_skills(query, skill_records)
        if callable(admit_skills)
        else {"admitted": [], "audits": {}, "diagnostics": {}}
    )
    return AdmissionResult(
        raw_experiences=admitted_raw,
        admitted_skills=list(skill_result.get("admitted", [])),
        audits=dict(skill_result.get("audits", {})),
        diagnostics=dict(skill_result.get("diagnostics", {})),
    )
