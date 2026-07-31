"""Core helpers for the CCEA evidence-sharing ablation."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from copy import deepcopy
from typing import Any, Mapping, Sequence

try:
    from eviscale.contracts import AtomicEvidence
except ImportError:
    class AtomicEvidence:
        def __init__(
            self,
            *,
            evidence_id: str,
            text: str,
            dimension: str,
            proposed_by: list[str],
            evidence_type: str = "VISUAL_FACT",
            metadata: dict[str, Any] | None = None,
        ) -> None:
            self.evidence_id = evidence_id
            self.text = text
            self.dimension = dimension
            self.proposed_by = proposed_by
            self.evidence_type = evidence_type
            self.metadata = metadata or {}


SOURCES = ("baseline", "raw", "skill")
MODEL_CONFIG = {
    "model": "qwen/qwen3-vl-30b-a3b-instruct",
    "temperature": 0.0,
    "top_p": 1.0,
    "seed": 13,
    "max_tokens": 1000,
    "retry_max_tokens": 4096,
    "max_inflight": 4,
}
STATUS_RANK = {
    "INVALID": 0,
    "NEI": 1,
    "PARTIAL": 2,
    "FULL": 3,
}


def load_json(text: str) -> dict[str, Any]:
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("expected a JSON object")
    return payload


def _answer_id(hypothesis: Mapping[str, Any]) -> str | None:
    if hypothesis.get("abstain"):
        return None
    locked = hypothesis.get("locked_answer")
    if isinstance(locked, Mapping):
        value = locked.get("option_id") or locked.get("answer_id")
    else:
        value = locked
    answer = str(value or "").strip().upper()
    return answer or None


def candidate_answers(row: Mapping[str, Any]) -> dict[str, str | None]:
    hypotheses = row.get("hypotheses") or {}
    return {
        source: _answer_id(hypotheses.get(source) or {})
        for source in SOURCES
    }


def candidate_set(row: Mapping[str, Any]) -> set[str]:
    return {
        answer
        for answer in candidate_answers(row).values()
        if answer
    }


def _digest(*parts: str) -> str:
    payload = "\0".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def anonymous_candidates(row: Mapping[str, Any]) -> list[dict[str, str]]:
    sample_id = str(row.get("sample_id") or "")
    candidates = []
    for source, answer in candidate_answers(row).items():
        if not answer:
            continue
        candidates.append(
            {
                "candidate_id": f"cand_{_digest(sample_id, source, answer)[:12]}",
                "answer": answer,
            }
        )
    return sorted(candidates, key=lambda item: item["candidate_id"])


def answer_only_prompt(
    candidates: Sequence[Mapping[str, str]],
) -> tuple[str, str]:
    system = (
        "You are a plurality voter. Select the answer value that appears most "
        "often among the anonymous candidate entries. Repeated values are "
        "separate votes. If the highest count is tied, select one tied value. "
        "Never return a value outside the candidate set. Return JSON only."
    )
    prompt = json.dumps(
        {
            "candidates": [
                {
                    "candidate_id": str(item["candidate_id"]),
                    "answer": str(item["answer"]),
                }
                for item in candidates
            ]
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return system, prompt


def voter_schema(candidates: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    answers = sorted({str(item["answer"]) for item in candidates})
    return {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "enum": answers,
            }
        },
        "required": ["answer"],
        "additionalProperties": False,
    }


def validate_voter_answer(
    payload: Mapping[str, Any],
    candidates: Sequence[Mapping[str, str]],
) -> str:
    answer = str(payload.get("answer") or "").strip().upper()
    allowed = {str(item.get("answer") or "").strip().upper() for item in candidates}
    if not answer or answer not in allowed:
        raise ValueError("voter answer must belong to the candidate set")
    return answer


def vote_diagnostics(
    candidates: Sequence[Mapping[str, str]],
    selected_answer: str,
) -> dict[str, Any]:
    counts = Counter(str(item["answer"]) for item in candidates)
    highest = max(counts.values()) if counts else 0
    leaders = sorted(
        answer for answer, count in counts.items()
        if count == highest
    )
    unique_majority = leaders[0] if len(leaders) == 1 else None
    return {
        "vote_counts": dict(sorted(counts.items())),
        "active_candidate_count": len(candidates),
        "unique_majority_answer": unique_majority,
        "no_majority": len(leaders) != 1,
        "tied_answers": leaders if len(leaders) > 1 else [],
        "unanimous": len(counts) == 1,
        "candidate_disagreement": len(counts) > 1,
        "majority_compliant": (
            selected_answer == unique_majority
            if unique_majority is not None
            else None
        ),
    }


def _proposal_index(row: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    adjudication = row.get("adjudication") or {}
    return {
        str(item["id"]): dict(item)
        for item in adjudication.get("evidence_proposals", [])
        if isinstance(item, Mapping) and item.get("id")
    }


def _source_evidence_index(
    row: Mapping[str, Any],
    source: str,
) -> dict[str, dict[str, Any]]:
    hypothesis = (row.get("hypotheses") or {}).get(source) or {}
    bundle = hypothesis.get("evidence_bundle") or {}
    result = {}
    for item in bundle.get("evidence", []) or []:
        if not isinstance(item, Mapping):
            continue
        identifier = str(
            item.get("evidence_id") or item.get("local_id") or ""
        )
        if identifier:
            result[identifier] = dict(item)
    return result


def _canonical_member(
    member_ids: Sequence[str],
    proposals: Mapping[str, Mapping[str, Any]],
) -> str:
    def key(identifier: str) -> tuple[int, str, str]:
        text = str((proposals.get(identifier) or {}).get("text") or "")
        normalized_digest = hashlib.sha256(
            text.strip().lower().encode("utf-8")
        ).hexdigest()
        return (-len(text), normalized_digest, identifier)

    return sorted(member_ids, key=key)[0]


def private_evidence(
    row: Mapping[str, Any],
    source: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if source not in SOURCES:
        raise ValueError(f"unknown source: {source}")
    adjudication = row.get("adjudication") or {}
    proposals = _proposal_index(row)
    source_evidence = _source_evidence_index(row, source)
    fusion_map = adjudication.get("evidence_fusion_map") or {}
    pool = []
    represented: set[str] = set()
    for evidence_id, group in sorted(fusion_map.items()):
        if not isinstance(group, Mapping):
            continue
        member_ids = [
            str(identifier)
            for identifier in group.get("member_ids", [])
            if str((proposals.get(str(identifier)) or {}).get("source") or "")
            == source
        ]
        if not member_ids:
            continue
        represented.update(member_ids)
        canonical = str(group.get("canonical_proposal_id") or "")
        if canonical not in member_ids:
            canonical = _canonical_member(member_ids, proposals)
        proposal = proposals[canonical]
        source_evidence_ids = sorted(
            {
                str((proposals.get(identifier) or {}).get("source_evidence_id"))
                for identifier in member_ids
                if (proposals.get(identifier) or {}).get("source_evidence_id")
            }
        )
        groundings = []
        for identifier in source_evidence_ids:
            groundings.extend(
                deepcopy((source_evidence.get(identifier) or {}).get("groundings") or [])
            )
        canonical_source_id = str(proposal.get("source_evidence_id") or "")
        canonical_original = source_evidence.get(canonical_source_id) or {}
        conditions = {
            str(key): deepcopy(value)
            for key, value in (canonical_original.get("metadata") or {}).items()
            if str(key) != "local_id"
        }
        pool.append(
            {
                "evidence_id": str(evidence_id),
                "text": str(proposal.get("text") or ""),
                "dimension": str(proposal.get("dimension") or ""),
                "evidence_type": str(
                    proposal.get("evidence_type") or "VISUAL_FACT"
                ),
                "proposed_by": [source],
                "metadata": {
                    "canonical_proposal_id": canonical,
                    "member_ids": sorted(member_ids),
                    "source_evidence_ids": source_evidence_ids,
                    "groundings": groundings,
                    **conditions,
                },
            }
        )

    orphan_ids = sorted(
        identifier
        for identifier, proposal in proposals.items()
        if str(proposal.get("source") or "") == source
        and identifier not in represented
    )
    for identifier in orphan_ids:
        proposal = proposals[identifier]
        source_evidence_id = str(proposal.get("source_evidence_id") or "")
        original = source_evidence.get(source_evidence_id) or {}
        conditions = {
            str(key): deepcopy(value)
            for key, value in (original.get("metadata") or {}).items()
            if str(key) != "local_id"
        }
        pool.append(
            {
                "evidence_id": f"AE_{_digest(str(row.get('sample_id') or ''), source, identifier)[:12]}",
                "text": str(proposal.get("text") or ""),
                "dimension": str(proposal.get("dimension") or ""),
                "evidence_type": str(
                    proposal.get("evidence_type") or "VISUAL_FACT"
                ),
                "proposed_by": [source],
                "metadata": {
                    "canonical_proposal_id": identifier,
                    "member_ids": [identifier],
                    "source_evidence_ids": (
                        [source_evidence_id] if source_evidence_id else []
                    ),
                    "groundings": deepcopy(original.get("groundings") or []),
                    **conditions,
                },
            }
        )

    pool.sort(
        key=lambda item: _digest(
            str(row.get("sample_id") or ""),
            source,
            str(item["evidence_id"]),
        )
    )
    id_map = {}
    for index, item in enumerate(pool, 1):
        original_id = str(item["evidence_id"])
        private_id = f"AE{index}"
        id_map[original_id] = private_id
        item["evidence_id"] = private_id
        item["metadata"]["original_atomic_evidence_id"] = original_id
    proposal_count = sum(
        str(proposal.get("source") or "") == source
        for proposal in proposals.values()
    )
    return pool, {
        "source": source,
        "proposal_count": proposal_count,
        "atomic_evidence_count": len(pool),
        "reduction_count": proposal_count - len(pool),
        "private_id_map": id_map,
        "replay_mode": "source_private_cached_fusion",
    }


def prompt_evidence(
    evidence: Sequence[Mapping[str, Any]],
) -> list[AtomicEvidence]:
    rows = []
    for item in evidence:
        metadata = item.get("metadata") or {}
        conditions = {
            str(key): deepcopy(value)
            for key, value in metadata.items()
            if key
            not in {
                "canonical_proposal_id",
                "member_ids",
                "source_evidence_ids",
                "original_atomic_evidence_id",
            }
        }
        if "skill_id" in conditions:
            conditions["procedure_id"] = conditions.pop("skill_id")
        evidence_type = {
            "RAW_TRANSFER": "TRANSFER_RELATION",
            "SKILL_APPLICATION": "PROCEDURE_APPLICATION",
        }.get(
            str(item.get("evidence_type") or "VISUAL_FACT").upper(),
            str(item.get("evidence_type") or "VISUAL_FACT"),
        )
        rows.append(
            AtomicEvidence(
                evidence_id=str(item.get("evidence_id") or ""),
                text=str(item.get("text") or ""),
                dimension=str(item.get("dimension") or ""),
                evidence_type=evidence_type,
                proposed_by=[],
                metadata=conditions,
            )
        )
    return rows


def source_neutral_verifier_text(text: str) -> str:
    return (
        text.replace("RAW_TRANSFER", "TRANSFER_RELATION")
        .replace("SKILL_APPLICATION", "PROCEDURE_APPLICATION")
    )


def _tie_key(sample_id: str, answer: str) -> str:
    return _digest(sample_id, answer)


def select_private_answer(
    sample_id: str,
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    answer_statuses: dict[str, str] = {}
    for record in records:
        answer = str(record.get("answer") or "").strip().upper()
        status = str(record.get("status") or "NEI").strip().upper()
        if not answer:
            continue
        if status not in STATUS_RANK:
            raise ValueError(f"unknown private bundle status: {status}")
        current = answer_statuses.get(answer)
        if current is None or STATUS_RANK[status] > STATUS_RANK[current]:
            answer_statuses[answer] = status
    if not answer_statuses:
        raise ValueError("private arbitration requires at least one candidate")
    best_rank = max(STATUS_RANK[status] for status in answer_statuses.values())
    tied = sorted(
        answer
        for answer, status in answer_statuses.items()
        if STATUS_RANK[status] == best_rank
    )
    final_answer = min(tied, key=lambda answer: _tie_key(sample_id, answer))
    return {
        "final_answer": final_answer,
        "selected_status": answer_statuses[final_answer],
        "answer_statuses": dict(sorted(answer_statuses.items())),
        "tied_answers": tied,
        "forced_choice_used": (
            len(tied) > 1 or best_rank <= STATUS_RANK["NEI"]
        ),
        "would_trigger_all_invalid_audit": best_rank == STATUS_RANK["INVALID"],
        "tie_break": "sha256_sample_answer" if len(tied) > 1 else None,
    }


def required_clause_ids(
    answer: str,
    clauses: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[str]:
    answers = "ABCD" if answer == "E" else (answer,)
    def identifier(clause: Any) -> str:
        if isinstance(clause, Mapping):
            return str(clause.get("clause_id") or "")
        return str(getattr(clause, "clause_id", "") or "")

    return [
        identifier(clause)
        for option in answers
        for clause in clauses.get(option, [])
        if identifier(clause)
    ]


def shared_result_row(row: Mapping[str, Any]) -> dict[str, Any]:
    decision = deepcopy(row.get("decision") or {})
    return {
        "sample_id": str(row.get("sample_id") or ""),
        "condition": "shared_atomic_evidence",
        "candidate_answers": candidate_answers(row),
        "candidate_set": sorted(candidate_set(row)),
        "candidate_disagreement": len(candidate_set(row)) > 1,
        "final_answer": decision.get("final_answer"),
        "decision": decision,
        "bundles": deepcopy(
            (row.get("adjudication") or {}).get("bundles") or {}
        ),
        "clause_verdicts": deepcopy(
            (row.get("adjudication") or {}).get("clause_verdicts") or {}
        ),
        "evidence_pool": deepcopy(
            (row.get("adjudication") or {}).get("atomic_evidence") or []
        ),
        "replay_mode": "full_cached_shared_result",
    }
