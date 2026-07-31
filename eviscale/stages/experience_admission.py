from __future__ import annotations

import inspect
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Mapping, Sequence

from eviscale.contracts import AdmissionResult, ExperienceRecord, InferenceInput
from eviscale.ports import AdmissionPolicy


def run_experience_admission(
    query: InferenceInput,
    *,
    policy: AdmissionPolicy,
    raw_experiences: Sequence[ExperienceRecord] = (),
    skill_records: Sequence[Mapping[str, Any]] = (),
    audit_feedback: Mapping[str, Any] | None = None,
    max_workers: int = 4,
) -> AdmissionResult:
    """Run task-owned admission without exposing rejected material downstream."""
    admit_raw = getattr(policy, "admit_raw", None)
    admit_skills = getattr(policy, "admit_skills", None)
    branch_elapsed: dict[str, float] = {}

    def raw_branch() -> Mapping[str, Any]:
        branch_started = time.perf_counter()
        if callable(admit_raw):
            result = admit_raw(
                query,
                raw_experiences,
                **(
                    {"audit_feedback": audit_feedback}
                    if "audit_feedback" in inspect.signature(admit_raw).parameters
                    else {}
                ),
            )
        else:
            result = {
                "admitted": list(policy.admit(query, raw_experiences)),
                "audits": {},
                "diagnostics": {},
            }
        branch_elapsed["raw"] = time.perf_counter() - branch_started
        return result

    def skill_branch() -> Mapping[str, Any]:
        branch_started = time.perf_counter()
        if callable(admit_skills):
            result = admit_skills(
                query,
                skill_records,
                **(
                    {"audit_feedback": audit_feedback}
                    if "audit_feedback" in inspect.signature(admit_skills).parameters
                    else {}
                ),
            )
        else:
            result = {"admitted": [], "audits": {}, "diagnostics": {}}
        branch_elapsed["skill"] = time.perf_counter() - branch_started
        return result

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(2, max_workers)) as executor:
        futures = {
            "raw": executor.submit(raw_branch),
            "skill": executor.submit(skill_branch),
        }
        raw_result = futures["raw"].result()
        skill_result = futures["skill"].result()
    elapsed = time.perf_counter() - started
    admitted_raw = list(raw_result.get("admitted", []))
    audits = dict(skill_result.get("audits", {}))
    audits["raw"] = dict(raw_result.get("audits", {}))
    diagnostics = dict(skill_result.get("diagnostics", {}))
    diagnostics["raw"] = dict(raw_result.get("diagnostics", {}))
    diagnostics["parallel_execution"] = {
        "branches": ["raw", "skill"],
        "barrier_reached": True,
        "elapsed_seconds": elapsed,
        "sequential_estimate_seconds": sum(branch_elapsed.values()),
        "speedup": (
            sum(branch_elapsed.values()) / elapsed if elapsed else 0.0
        ),
        "branch_elapsed_seconds": dict(branch_elapsed),
        "max_workers": min(2, max_workers),
    }
    return AdmissionResult(
        raw_experiences=admitted_raw,
        admitted_skills=list(skill_result.get("admitted", [])),
        audits=audits,
        diagnostics=diagnostics,
    )
