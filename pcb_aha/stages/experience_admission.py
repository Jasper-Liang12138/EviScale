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
    admit_raw = getattr(policy, "admit_raw", None)
    raw_result = (
        admit_raw(query, raw_experiences)
        if callable(admit_raw)
        else {
            "admitted": list(policy.admit(query, raw_experiences)),
            "audits": {},
            "diagnostics": {},
        }
    )
    admitted_raw = list(raw_result.get("admitted", []))
    admit_skills = getattr(policy, "admit_skills", None)
    skill_result = (
        admit_skills(query, skill_records)
        if callable(admit_skills)
        else {"admitted": [], "audits": {}, "diagnostics": {}}
    )
    audits = dict(skill_result.get("audits", {}))
    audits["raw"] = dict(raw_result.get("audits", {}))
    diagnostics = dict(skill_result.get("diagnostics", {}))
    diagnostics["raw"] = dict(raw_result.get("diagnostics", {}))
    return AdmissionResult(
        raw_experiences=admitted_raw,
        admitted_skills=list(skill_result.get("admitted", [])),
        audits=audits,
        diagnostics=diagnostics,
    )
