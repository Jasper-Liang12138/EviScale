from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, Mapping, Sequence

from pcb_aha.contracts import AtomicObservation, InferenceInput, OptionClause


SYSTEM_ADMISSION = (
    "You are an experience-admission auditor. Decide transferability without "
    "answering the current problem. Return only the requested JSON."
)
SYSTEM_BASELINE = (
    "You generate one hypothesis from the current input only. Do not use external "
    "experience. Return only the requested JSON."
)
SYSTEM_RAW = (
    "You generate one hypothesis using only admitted raw experience and the current "
    "input. Historical answers are never answer keys. Return only JSON."
)
SYSTEM_SKILL = (
    "You generate one hypothesis using only admitted procedural skills and the "
    "current input. Skills are procedures, not current evidence. Return only JSON."
)
SYSTEM_CCEA_VERIFY = (
    "You are a source-fair evidence verifier. Judge only whether the current input "
    "supports each observation. Never vote by source or rewrite locked answers. "
    "Return only JSON."
)
SYSTEM_CCEA_ALIGN = (
    "You align verified evidence to locked candidate clauses. Do not choose a winner, "
    "add candidates, or use source identity. Return only JSON."
)
SYSTEM_CCEA_COMPARE = (
    "You compare only the supplied tied candidates using current-input evidence. "
    "Never use source identity, candidate order, or historical accuracy. Return only JSON."
)


def compact_retry(prompt: str) -> str:
    return (
        prompt
        + "\nRETRY: Return exactly one compact JSON object with no markdown, "
        "explanation, duplicate object, or trailing text."
    )


class PromptComposer:
    """Combines immutable AHA fairness rules with adapter-owned task context."""

    def __init__(self, adapter: Any) -> None:
        self.adapter = adapter

    def _query(self, query: InferenceInput) -> Mapping[str, Any]:
        return {
            "sample_id": query.sample_id,
            "question": query.question,
            "options": [option.to_dict() for option in query.options],
            "metadata": dict(query.metadata),
        }

    def _task_context(self, role: str, query: InferenceInput) -> Mapping[str, Any]:
        context = getattr(self.adapter, "prompt_context", None)
        return dict(context(role, query)) if callable(context) else {}

    def hypothesis(
        self,
        source: str,
        query: InferenceInput,
        *,
        admitted_raw: Sequence[Mapping[str, Any]] = (),
        admitted_skills: Sequence[Mapping[str, Any]] = (),
    ) -> tuple[str, str]:
        systems = {
            "baseline": SYSTEM_BASELINE,
            "raw": SYSTEM_RAW,
            "skill": SYSTEM_SKILL,
        }
        if source not in systems:
            raise ValueError(f"unsupported source: {source}")
        payload = {
            "query": self._query(query),
            "task_context": self._task_context(source, query),
            "admitted_raw": list(admitted_raw) if source == "raw" else [],
            "admitted_skills": list(admitted_skills) if source == "skill" else [],
        }
        rules = {
            "baseline": "Use only the current input.",
            "raw": (
                "Use only admitted raw fields and re-check every claim on the current "
                "input. If admitted_raw is empty, inspect only the current input and "
                "produce an independent current-only hypothesis."
            ),
            "skill": "Apply admitted procedures; re-check every observation on the current input.",
        }
        schema_factory = getattr(self.adapter, "hypothesis_schema", None)
        schema = (
            schema_factory(source)
            if callable(schema_factory)
            else {"answer": "...", "observations": [], "claims": [], "reason": "..."}
        )
        prompt = (
            f"{json.dumps(payload, ensure_ascii=False)}\n{rules[source]} "
            f"Return exactly this schema: {json.dumps(schema, ensure_ascii=False)}."
        )
        return systems[source], prompt

    def hypothesis_repair(
        self,
        source: str,
        query: InferenceInput,
        invalid_payload: Mapping[str, Any],
        *,
        admitted_raw: Sequence[Mapping[str, Any]] = (),
        admitted_skills: Sequence[Mapping[str, Any]] = (),
    ) -> tuple[str, str]:
        system, original = self.hypothesis(
            source,
            query,
            admitted_raw=admitted_raw,
            admitted_skills=admitted_skills,
        )
        return system, (
            f"{original}\n[Invalid Initial Hypothesis]\n"
            f"{json.dumps(dict(invalid_payload), ensure_ascii=False)}\n"
            "Repair once. Preserve source isolation and use only current-input evidence."
        )

    def verify_observations(
        self,
        query: InferenceInput,
        observations: Sequence[AtomicObservation],
    ) -> tuple[str, str]:
        payload = {
            "query": self._query(query),
            "task_context": self._task_context("evidence", query),
            "observations": [
                {"id": row.observation_id, "text": row.text, "dimension": row.dimension}
                for row in observations
            ],
        }
        return SYSTEM_CCEA_VERIFY, (
            f"{json.dumps(payload, ensure_ascii=False)}\nJudge each observation only "
            "against the current input. Return exactly: {\"verification\":[{\"id\":"
            "\"AO1\",\"status\":\"VERIFIED|REFUTED|UNKNOWN\","
            "\"visible_evidence\":\"...\"}]}"
        )

    def alignment(
        self,
        query: InferenceInput,
        candidate_ids: Sequence[str],
        clauses: Mapping[str, Sequence[OptionClause]],
        observations: Sequence[AtomicObservation],
        *,
        primary: Mapping[str, Any] | None = None,
    ) -> tuple[str, str]:
        payload = {
            "query": self._query(query),
            "task_context": self._task_context("semantics", query),
            "locked_candidates": list(candidate_ids),
            "clauses": {
                candidate_id: [asdict(clause) for clause in rows]
                for candidate_id, rows in clauses.items()
            },
            "verified_observations": [
                asdict(row) for row in observations if row.status.value == "VERIFIED"
            ],
        }
        if primary is not None:
            payload["primary_alignment"] = dict(primary)
        first_candidate = next(iter(candidate_ids), "candidate")
        first_clause = next(
            (
                clause.clause_id
                for candidate_id in candidate_ids
                for clause in clauses.get(candidate_id, ())
            ),
            "candidate:clause:1",
        )
        output_schema = {
            "query_mode": "SELECT_TRUE|SELECT_FALSE",
            "query_mode_reason": "brief reason",
            "arguments": [{
                "id": "ARG1",
                "observation_ids": ["AO1"],
                "dimension": "evidence dimension",
                "answer": first_candidate,
                "clause_id": first_clause,
                "short_claim": "brief evidence claim",
            }],
            "alignments": {
                candidate_id: {
                    clause.clause_id: {
                        "status": "SUPPORTS|REFUTES|NEI",
                        "argument_ids": ["ARG1"],
                    }
                    for clause in candidate_clauses
                }
                for candidate_id, candidate_clauses in clauses.items()
            },
        }
        return SYSTEM_CCEA_ALIGN, (
            f"{json.dumps(payload, ensure_ascii=False, default=str)}\n"
            "Return exactly one JSON object matching this schema: "
            f"{json.dumps(output_schema, ensure_ascii=False, indent=2)}\n"
            "Keep arguments as an array and alignments as a nested object even when "
            "they are empty. Every non-NEI clause must cite a verified observation. "
            "Do not return a winner or additional top-level keys."
        )

    def compare(
        self,
        query: InferenceInput,
        tied_ids: Sequence[str],
        clauses: Mapping[str, Sequence[OptionClause]],
        observations: Sequence[AtomicObservation],
        *,
        forced: bool,
    ) -> tuple[str, str]:
        payload = {
            "query": self._query(query),
            "tied_candidates": list(tied_ids),
            "clauses": {
                candidate_id: [asdict(clause) for clause in clauses.get(candidate_id, ())]
                for candidate_id in tied_ids
            },
            "verified_observations": [
                asdict(row) for row in observations if row.status.value == "VERIFIED"
            ],
        }
        instruction = (
            "Choose exactly one tied candidate."
            if forced
            else "Return a winner only if discriminative evidence is decisive; otherwise null."
        )
        return SYSTEM_CCEA_COMPARE, (
            f"{json.dumps(payload, ensure_ascii=False, default=str)}\n{instruction} "
            "The winner must be one of tied_candidates."
        )
