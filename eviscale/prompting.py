from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from eviscale.budgeting import dedupe_text_rows, estimate_text_tokens
from eviscale.contracts import (
    AtomicEvidence,
    InferenceInput,
    OptionClause,
)
from eviscale.evidence_fusion import EvidenceProposal


SYSTEM_ADMISSION = (
    "You are an experience-admission auditor. Decide transferability without "
    "answering the current problem. Return only the requested JSON."
)
SYSTEM_SHG_COMMON = (
    "Return exactly one locked hypothesis using one allowed answer and the requested "
    "JSON. Do not read another source's answer or use source agreement as a vote."
)
SYSTEM_BASELINE = SYSTEM_SHG_COMMON + (
    " Inspect the current input independently and answer directly. Use no external "
    "experience or Skill."
)
SYSTEM_RAW = SYSTEM_SHG_COMMON + (
    " Separate CURRENT INPUT from HISTORICAL EXPERIENCE. Historical answers are never "
    "answer keys. Transfer a useful visual pattern only after current verification."
)
SYSTEM_SKILL = SYSTEM_SHG_COMMON + (
    " Apply admitted Skill procedures to the current input. Skills are procedures, not "
    "current evidence. Check applicability, required visual fields, and failure boundaries."
)
SYSTEM_SOURCE_GROUNDED_COMMON = (
    "You produce one source-isolated answer and a compact set of grounded evidence supporting "
    "that answer. Every returned evidence item must materially support the returned answer; "
    "omit background observations that do not. First inspect the allowed inputs, then choose "
    "the answer and retain only its strongest grounded evidence. Return no claims, rationale, "
    "or fields outside the schema. Never use source agreement or another source's answer."
)
SYSTEM_BASELINE_GROUNDED = SYSTEM_SOURCE_GROUNDED_COMMON + (
    " Use only the current input and current image. Every evidence item must be a directly "
    "visible current-image fact."
)
SYSTEM_RAW_GROUNDED = SYSTEM_SOURCE_GROUNDED_COMMON + (
    " Separate current and historical assets. A RAW_TRANSFER item must connect a visible "
    "current cue to a historical pattern and state both its transfer condition and limit. "
    "Never inherit a historical answer or historical image fact as a current fact."
)
SYSTEM_SKILL_GROUNDED = SYSTEM_SOURCE_GROUNDED_COMMON + (
    " Treat Skills as procedures rather than evidence. A SKILL_APPLICATION item is valid only "
    "when its premise is visibly satisfied on the current image, applicability is APPLICABLE, "
    "and its failure boundary is explicitly checked and not triggered."
)

SHG_PROTOCOLS = {
    "baseline": (
        "BASELINE: Reason directly from the current input. Use no admitted_raw or "
        "admitted_skills."
    ),
    "raw": (
        "RAW: Use admitted_raw only to transfer a visual comparison pattern, verify that "
        "pattern on the current input, and fall back to current-only reasoning when it "
        "does not transfer. Never inherit a historical answer or fact."
    ),
    "skill": (
        "SKILL: For each admitted Skill, check applicability and required visual fields, "
        "execute its procedure on the current input, stop at a failure boundary, record "
        "observed fields and operation results, and map the result to one option. Use "
        "multiple Skills as complementary procedures, never as votes."
    ),
}

SHG_AUDIT_PROTOCOLS = {
    "baseline": (
        "For audit feedback, re-check the current input directly."
    ),
    "raw": (
        "For audit feedback, re-test transfer on the current input; do not copy history."
    ),
    "skill": (
        "For audit feedback, re-run the relevant Skill procedure for the missing visual "
        "dimension and check its failure boundary."
    ),
}
SYSTEM_CCEA_FUSION = (
    "You are an atomic-evidence equivalence planner. Return only groups of input "
    "evidence items that express the same complete visually verifiable proposition. "
    "Do not verify facts, answer a question, inspect an image, rewrite text, generate "
    "facts, split evidence items, infer concepts, or use source agreement. Return only JSON."
)
SYSTEM_CCEA_CLAUSE_VERIFIER = (
    "You are an independent visual evidence auditor for exactly one anonymous Clause. "
    "Re-inspect the current image, audit every supplied evidence item, resolve false or "
    "inapplicable evidence, and directly return ENTAILED, CONTRADICTED, or NEI. Use only the "
    "supplied evidence pool; do not invent or output new evidence. Return only JSON.\n\n"
    "Silent audit protocol:\n"
    "1. Interpret every condition in the complete Clause.\n"
    "2. Check each visual fact against the current image.\n"
    "3. Check RAW_TRANSFER conditions and limits.\n"
    "4. Check SKILL_APPLICATION applicability and failure boundaries.\n"
    "5. Search separately for support and explicit counterevidence.\n"
    "6. Use the image to reject false evidence before resolving conflicts.\n\n"
    "Decision rules:\n"
    "- ENTAILED requires sufficient trusted evidence for the complete Clause.\n"
    "- CONTRADICTED requires trusted evidence that explicitly establishes the opposite.\n"
    "- Missing, merely related, or incomplete evidence is NEI, never CONTRADICTED.\n"
    "- A Clause may require several decisive evidence items.\n"
    "- Do not mechanically return NEI for conflict: first reject image-refuted or condition-"
    "violating evidence. Use UNRESOLVED_CONFLICT only when the image cannot resolve it.\n"
    "- Never choose an answer, compute AND/OR, use source identity, or use evidence count.\n\n"
    "Calibration examples:\n"
    "1. Green-object evidence fully matches 'the object is green': ENTAILED.\n"
    "2. Circular-body plus eight-pin evidence jointly matches a complete compound Clause: "
    "ENTAILED with both IDs decisive.\n"
    "3. Four visible pins versus a three-pin Clause: CONTRADICTED.\n"
    "4. Circular appearance alone versus a sensor-function Clause: NEI with "
    "INSUFFICIENT_EVIDENCE.\n"
    "5. Left/right claims conflict, but the image visibly places the object on the left: "
    "reject the right-side evidence and return ENTAILED."
)
SYSTEM_CCEA_COMPARE = (
    "You compare only the supplied tied candidates using current-input evidence. "
    "Never use source identity, candidate order, or historical accuracy. Return only JSON."
)


def _opaque_id(sample_id: str, kind: str, value: str) -> str:
    digest = hashlib.sha256(
        f"{sample_id}\0{kind}\0{value}".encode("utf-8")
    ).hexdigest()[:12]
    return f"{kind}_{digest}"


@dataclass(frozen=True)
class CCEAPromptMask:
    """Sample-local opaque identifiers used only at the CCEA VLM boundary."""

    candidate_aliases: Mapping[str, str]
    clause_aliases: Mapping[str, str]
    option_order: tuple[str, ...]
    opaque: bool = True

    @classmethod
    def create(
        cls,
        query: InferenceInput,
        candidate_ids: Sequence[str] | set[str],
        clauses: Mapping[str, Sequence[OptionClause]],
        *,
        opaque: bool = True,
    ) -> "CCEAPromptMask":
        identifiers = set(candidate_ids)
        identifiers.update(option.option_id for option in query.options)
        identifiers.update(clauses)
        candidate_aliases = {
            identifier: (
                _opaque_id(query.sample_id, "candidate", identifier)
                if opaque
                else identifier
            )
            for identifier in sorted(identifiers)
        }
        clause_aliases = {
            clause.clause_id: (
                _opaque_id(query.sample_id, "clause", clause.clause_id)
                if opaque
                else clause.clause_id
            )
            for rows in clauses.values()
            for clause in rows
        }
        option_order = (
            tuple(sorted(
                (option.option_id for option in query.options),
                key=lambda option_id: _opaque_id(query.sample_id, "order", option_id),
            ))
            if opaque
            else tuple(option.option_id for option in query.options)
        )
        return cls(candidate_aliases, clause_aliases, option_order, opaque)

    def encode_candidate(self, candidate_id: str) -> str:
        return self.candidate_aliases[candidate_id]

    def encode_clause(self, clause_id: str) -> str:
        return self.clause_aliases[clause_id]

    def decode_winner(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        decoded = dict(payload)
        aliases = {alias: original for original, alias in self.candidate_aliases.items()}
        winner = decoded.get("winner")
        if winner is not None:
            decoded["winner"] = aliases.get(str(winner), str(winner))
        return decoded

    def decode_clause_verdicts(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        aliases = {alias: original for original, alias in self.clause_aliases.items()}
        results = []
        for raw in payload.get("results", []):
            if not isinstance(raw, Mapping):
                continue
            row = dict(raw)
            clause_id = str(row.get("clause_id") or "")
            row["clause_id"] = aliases.get(clause_id, clause_id)
            results.append(row)
        return {"results": results}

    def decode_clause_verdict(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        decoded = dict(payload)
        aliases = {alias: original for original, alias in self.clause_aliases.items()}
        clause_id = str(decoded.get("clause_id") or "")
        decoded["clause_id"] = aliases.get(clause_id, clause_id)
        return decoded


def compact_retry(prompt: str) -> str:
    return (
        prompt
        + "\nRETRY: Return exactly one compact JSON object with no markdown, "
        "explanation, duplicate object, or trailing text."
    )


class PromptComposer:
    """Combines immutable EviScale fairness rules with adapter-owned task context."""

    def __init__(self, adapter: Any) -> None:
        self.adapter = adapter

    def _query(
        self,
        query: InferenceInput,
        mask: CCEAPromptMask | None = None,
    ) -> Mapping[str, Any]:
        if mask is not None and mask.opaque:
            option_by_id = {option.option_id: option for option in query.options}
            return {
                "sample_id": query.sample_id,
                "question": query.question,
                "options": [
                    {
                        "option_id": mask.encode_candidate(option_id),
                        "content": option_by_id[option_id].content,
                    }
                    for option_id in mask.option_order
                ],
            }
        return {
            "sample_id": query.sample_id,
            "question": query.question,
            "options": [option.to_dict() for option in query.options],
            "metadata": dict(query.metadata),
        }

    def _task_context(self, role: str, query: InferenceInput) -> Mapping[str, Any]:
        context = getattr(self.adapter, "prompt_context", None)
        return dict(context(role, query)) if callable(context) else {}

    def _ccea_task_context(self, role: str, query: InferenceInput) -> Mapping[str, Any]:
        return {
            key: value
            for key, value in self._task_context(role, query).items()
            if key != "answer_schema"
        }

    def _masked_task_context(
        self,
        role: str,
        query: InferenceInput,
        mask: CCEAPromptMask | None,
    ) -> Mapping[str, Any]:
        return (
            self._ccea_task_context(role, query)
            if mask is not None and mask.opaque
            else self._task_context(role, query)
        )

    @staticmethod
    def _audit_dimensions(
        audit_feedback: Mapping[str, Any] | None,
    ) -> Mapping[str, Any]:
        feedback = dict(audit_feedback or {})
        return {
            "failed_clauses": dedupe_text_rows(feedback.get("failed_clauses", [])),
            "missing_evidence_dimensions": dedupe_text_rows(
                feedback.get("missing_evidence_dimensions", [])
            ),
        }

    @staticmethod
    def _budget_payload(
        payload: Mapping[str, Any],
        *,
        limit: int,
        trimmable_keys: Sequence[str],
    ) -> tuple[str, Mapping[str, Any]]:
        prepared = json.loads(json.dumps(payload, ensure_ascii=False, default=str))
        dropped: dict[str, int] = {}
        for key in trimmable_keys:
            rows = prepared.get(key)
            while isinstance(rows, list) and rows and estimate_text_tokens(prepared) > limit:
                rows.pop()
                dropped[key] = dropped.get(key, 0) + 1
        estimated = estimate_text_tokens(prepared)
        return json.dumps(prepared, ensure_ascii=False), {
            "input_token_limit": limit,
            "estimated_input_tokens": estimated,
            "dropped_items": dropped,
            "protected_over_budget": estimated > limit,
        }

    def source_grounded_hypothesis(
        self,
        source: str,
        query: InferenceInput,
        *,
        assets: Sequence[Mapping[str, Any]],
        admitted_raw: Sequence[Mapping[str, Any]] = (),
        admitted_skills: Sequence[Mapping[str, Any]] = (),
        audit_feedback: Mapping[str, Any] | None = None,
        excluded_answer_ids: Sequence[str] = (),
        input_token_limit: int,
        invalid_payload: Mapping[str, Any] | None = None,
    ) -> tuple[str, str, Mapping[str, Any]]:
        systems = {
            "baseline": SYSTEM_BASELINE_GROUNDED,
            "raw": SYSTEM_RAW_GROUNDED,
            "skill": SYSTEM_SKILL_GROUNDED,
        }
        if source not in systems:
            raise ValueError(f"unsupported source: {source}")
        excluded = set(excluded_answer_ids)
        payload = {
            "query": self._query(query),
            "task_context": self._task_context(f"{source}_source_grounded", query),
            "image_sequence": list(assets),
            "admitted_raw": list(admitted_raw)[:2] if source == "raw" else [],
            "admitted_skills": list(admitted_skills)[:3] if source == "skill" else [],
            "audit_feedback": dict(audit_feedback or {}),
            "excluded_answer_ids": sorted(excluded),
            "allowed_answer_ids": [
                option.option_id for option in query.options
                if option.option_id not in excluded
            ],
        }
        if invalid_payload is not None:
            payload["invalid_initial_response"] = dict(invalid_payload)
        serialized, diagnostics = self._budget_payload(
            payload,
            limit=input_token_limit,
            trimmable_keys=("admitted_raw", "admitted_skills"),
        )
        protocol = {
            "baseline": (
                "Return only VISUAL_FACT evidence grounded on the current asset."
            ),
            "raw": (
                "Use VISUAL_FACT for current visible facts. Use RAW_TRANSFER only when a "
                "visible current cue supports transfer from an admitted historical pattern; "
                "fill transfer_condition and transfer_limit."
            ),
            "skill": (
                "Use VISUAL_FACT for current visible facts. Use SKILL_APPLICATION only for "
                "an admitted Skill whose premise is visibly met; fill skill_id, APPLICABLE, "
                "and the checked failure_boundary."
            ),
        }[source]
        return systems[source], (
            f"{serialized}\n{protocol}\n"
            "Return answer plus at most five evidence items. Every evidence item must support "
            "that answer and use a unique local_id E1-E5. Do not return neutral background "
            "facts, claims, rationale, evidence-to-answer mappings, or extra fields. Every "
            "item requires evidence_type, content, dimension, and grounding with asset_id, "
            "region_description, and bbox_norm (null if unavailable). Use empty strings for "
            "type-specific fields that do not apply. Return null answer with an empty evidence "
            "array only when no allowed answer has grounded support. Never return an excluded "
            "answer. Return exactly the structured-output schema."
        ), diagnostics

    def hypothesis(
        self,
        source: str,
        query: InferenceInput,
        *,
        admitted_raw: Sequence[Mapping[str, Any]] = (),
        admitted_skills: Sequence[Mapping[str, Any]] = (),
        audit_feedback: Mapping[str, Any] | None = None,
        excluded_answer_ids: Sequence[str] = (),
    ) -> tuple[str, str]:
        systems = {"baseline": SYSTEM_BASELINE, "raw": SYSTEM_RAW, "skill": SYSTEM_SKILL}
        if source not in systems:
            raise ValueError(f"unsupported source: {source}")
        payload = {
            "query": self._query(query),
            "task_context": self._task_context(source, query),
            "admitted_raw": list(admitted_raw) if source == "raw" else [],
            "admitted_skills": list(admitted_skills) if source == "skill" else [],
            "audit_feedback": dict(audit_feedback or {}),
            "excluded_answer_ids": list(excluded_answer_ids),
            "allowed_answer_ids": [
                option.option_id
                for option in query.options
                if option.option_id not in set(excluded_answer_ids)
            ],
        }
        schema_factory = getattr(self.adapter, "hypothesis_schema", None)
        schema = (
            schema_factory(source)
            if callable(schema_factory)
            else {"answer": "...", "observations": [], "claims": [], "reason": "..."}
        )
        prompt = (
            f"{json.dumps(payload, ensure_ascii=False)}\n"
            f"{SHG_PROTOCOLS[source]}\n"
            f"{SHG_AUDIT_PROTOCOLS[source]}\n"
            "Use audit_feedback only as stated above. Never return an excluded answer. "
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
        audit_feedback: Mapping[str, Any] | None = None,
        excluded_answer_ids: Sequence[str] = (),
    ) -> tuple[str, str]:
        system, original = self.hypothesis(
            source,
            query,
            admitted_raw=admitted_raw,
            admitted_skills=admitted_skills,
            audit_feedback=audit_feedback,
            excluded_answer_ids=excluded_answer_ids,
        )
        return system, (
            f"{original}\n[Invalid Initial Hypothesis]\n"
            f"{json.dumps(dict(invalid_payload), ensure_ascii=False)}\n"
            "Repair once. Re-run the complete source-specific protocol above; preserve "
            "source isolation and use only the allowed source material."
        )

    def plan_evidence_fusion(
        self,
        proposals: Sequence[EvidenceProposal],
    ) -> tuple[str, str]:
        payload = {"evidence": [row.prompt_payload() for row in proposals]}
        return SYSTEM_CCEA_FUSION, (
            f"{json.dumps(payload, ensure_ascii=False)}\n"
            "Use a conservative exact-paraphrase test. Most evidence items should remain "
            "singletons. Referring to the same object or image is not equivalence; being "
            "related, compatible, or mutually supportive is not equivalence; being true "
            "at the same time is not equivalence. Create a group only when every pair "
            "states the same complete visual proposition: same entity and scope, same "
            "attribute, same number or label, same polarity, same direction or spatial "
            "relation, and same certainty. Every member must fully replace every other "
            "member without adding or losing any condition. Never merge A versus A and B, "
            "three versus two, left versus right, has versus may have, or a shape versus "
            "that shape with an added feature. If any pair differs in one detail, omit the "
            "entire group. Do not form a group through chained partial overlap. Groups must "
            "be disjoint, contain at least two input ids, and each id may occur in at most "
            "one group. Omit every uncertain merge. An empty merge_groups array is valid "
            "and preferred when there are no exact paraphrases. Do not output text, "
            "dimensions, reasons, confidence, or unlisted ids. Return "
            "exactly one compact object: {\"merge_groups\":[{\"member_ids\":["
            "\"evidence_id_1\",\"evidence_id_2\"]}]}"
        )

    def clause_verifier(
        self,
        evidence: Sequence[AtomicEvidence],
        clause: OptionClause,
        *,
        mask: CCEAPromptMask,
    ) -> tuple[str, str]:
        clause_row = {
            "clause_id": mask.encode_clause(clause.clause_id),
            "text": clause.text,
        }
        evidence_rows = [
            {
                "evidence_id": row.evidence_id,
                "evidence_type": row.evidence_type,
                "text": row.text,
                "dimension": row.dimension,
                "conditions": dict(row.metadata),
            }
            for row in evidence
        ]
        payload = {"atomic_evidence": evidence_rows, "clause": clause_row}
        example = {
            "clause_id": clause_row["clause_id"],
            "truth": "NEI",
            "decisive_evidence_ids": [],
            "opposing_evidence_ids": [],
            "rejected_evidence": [],
            "nei_reason": "INSUFFICIENT_EVIDENCE",
        }
        return SYSTEM_CCEA_CLAUSE_VERIFIER, (
            f"{json.dumps(payload, ensure_ascii=False)}\n"
            "Audit exactly this one Clause. decisive_evidence_ids contain the trusted items "
            "that determine truth. opposing_evidence_ids contain considered but overruled "
            "counterevidence. rejected_evidence must use only the allowed reason codes. A "
            "non-NEI verdict requires at least one decisive ID. NEI requires a nei_reason. "
            "Use only supplied IDs and return no additional fields. Output shape example: "
            f"{json.dumps(example, ensure_ascii=False)}"
        )

    def compare(
        self,
        tied_ids: Sequence[str],
        clauses: Mapping[str, Sequence[OptionClause]],
        evidence: Sequence[AtomicEvidence],
        verdicts: Mapping[str, Any],
        bundles: Mapping[str, Any],
        *,
        forced: bool,
        mask: CCEAPromptMask | None = None,
    ) -> tuple[str, str]:
        def verdict_payload(clause_id: str) -> Mapping[str, Any]:
            value = verdicts.get(clause_id, {})
            if hasattr(value, "truth"):
                return {
                    "truth": value.truth.value,
                    "evidence_ids": list(value.decisive_evidence_ids),
                }
            return {
                "truth": str(value.get("truth") or "NEI"),
                "evidence_ids": list(value.get("decisive_evidence_ids", [])),
            }

        def bundle_payload(candidate_id: str) -> Mapping[str, Any]:
            value = bundles[candidate_id]
            if hasattr(value, "status"):
                return {
                    "status": value.status.value,
                    "expression_truth": value.expression_truth.value,
                }
            return {
                "status": str(value.get("status") or "NEI"),
                "expression_truth": str(value.get("expression_truth") or "NEI"),
            }

        aliases = {
            candidate_id: mask.encode_candidate(candidate_id) if mask else candidate_id
            for candidate_id in tied_ids
        }
        payload = {
            "tied_candidates": [aliases[candidate_id] for candidate_id in tied_ids],
            "clauses": {
                aliases[candidate_id]: [
                    {
                        "clause_id": mask.encode_clause(clause.clause_id) if mask else clause.clause_id,
                        "text": clause.text,
                        **verdict_payload(clause.clause_id),
                    }
                    for clause in clauses.get(candidate_id, ())
                ]
                for candidate_id in tied_ids
            },
            "atomic_evidence": [
                {"evidence_id": row.evidence_id, "text": row.text, "dimension": row.dimension}
                for row in evidence
            ],
            "bundles": {
                aliases[candidate_id]: bundle_payload(candidate_id)
                for candidate_id in tied_ids
                if candidate_id in bundles
            },
        }
        instruction = (
            "Choose exactly one tied candidate."
            if forced
            else "Return a winner only if discriminative evidence is decisive; otherwise null."
        )
        return SYSTEM_CCEA_COMPARE, (
            f"{json.dumps(payload, ensure_ascii=False, default=str)}\n{instruction} "
            "The winner must be one of tied_candidates. Do not use source identity, "
            "answer order, evidence count, or any information outside this payload."
        )
