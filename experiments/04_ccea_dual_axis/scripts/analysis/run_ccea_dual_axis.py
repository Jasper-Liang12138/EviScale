#!/usr/bin/env python3
"""Conservative trace-only CCEA dual-axis replay.

This script never calls a model. It reuses cached Clause Verdicts and
conservatively downgrades a non-NEI verdict when its decisive evidence is
removed by an evidence-source subset.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import statistics
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eviscale.contracts import (  # noqa: E402
    AnswerBundle,
    BundleStatus,
    CCEADecision,
    ClauseLogic,
    ClauseTruth,
    DecisionStatus,
    OptionClause,
    QueryPolarity,
    QuestionSemantics,
)
from eviscale.stages.evidence_adjudication import (  # noqa: E402
    _expression_truth,
    build_answer_bundles,
    select_by_evidence,
)

SOURCES = ("baseline", "raw", "skill")
CONFIGS = tuple((kc, ke) for kc in range(1, 4) for ke in range(1, kc + 1))


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _json_default(value: Any) -> Any:
    if hasattr(value, "value"):
        return value.value
    raise TypeError(type(value).__name__)


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")


def source_subsets() -> List[Dict[str, Any]]:
    result = []
    for kc, ke in CONFIGS:
        for candidate_tuple in itertools.combinations(SOURCES, kc):
            for evidence_tuple in itertools.combinations(candidate_tuple, ke):
                candidates = tuple(candidate_tuple)
                evidence = tuple(evidence_tuple)
                result.append(
                    {
                        "config": f"k{kc}_e{ke}",
                        "k_c": kc,
                        "k_E": ke,
                        "candidate_sources": list(candidates),
                        "evidence_sources": list(evidence),
                        "subset_id": (
                            f"k{kc}_e{ke}__C-{'-'.join(candidates)}"
                            f"__E-{'-'.join(evidence)}"
                        ),
                    }
                )
    return result


def _answer_id(hypothesis: Mapping[str, Any]) -> str | None:
    if hypothesis.get("abstain"):
        return None
    locked = hypothesis.get("locked_answer")
    value = locked.get("option_id") or locked.get("answer_id") if isinstance(locked, Mapping) else locked
    value = str(value or "").strip().upper()
    return value or None


def candidate_view(row: Mapping[str, Any], sources: Sequence[str]) -> Tuple[Dict[str, str | None], Set[str]]:
    hypotheses = row.get("hypotheses") or {}
    by_source = {source: _answer_id(hypotheses.get(source) or {}) for source in sources}
    return by_source, {value for value in by_source.values() if value}


def _proposal_index(adjudication: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {
        str(item["id"]): dict(item)
        for item in adjudication.get("evidence_proposals", [])
        if isinstance(item, Mapping) and item.get("id")
    }


def _source_evidence_index(row: Mapping[str, Any]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    result = {}
    for source, hypothesis in (row.get("hypotheses") or {}).items():
        for item in ((hypothesis or {}).get("evidence_bundle") or {}).get("evidence", []) or []:
            if isinstance(item, Mapping) and item.get("evidence_id"):
                result[(str(source), str(item["evidence_id"]))] = dict(item)
    return result


def _canonical_member(ids: Sequence[str], proposals: Mapping[str, Mapping[str, Any]]) -> str:
    def key(identifier: str) -> Tuple[int, str, str]:
        text = str((proposals.get(identifier) or {}).get("text") or "")
        digest = hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest()
        return (-len(text), digest, identifier)

    return sorted(ids, key=key)[0]


def restricted_evidence(
    row: Mapping[str, Any], evidence_sources: Sequence[str]
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    adjudication = row.get("adjudication") or {}
    allowed = set(evidence_sources)
    proposals = _proposal_index(adjudication)
    source_evidence = _source_evidence_index(row)
    fusion_map = adjudication.get("evidence_fusion_map") or {}
    full_atomic = adjudication.get("atomic_evidence") or []

    if allowed == set(SOURCES):
        proposal_count = len(adjudication.get("evidence_proposals") or [])
        return deepcopy(full_atomic), {
            "proposal_count": proposal_count,
            "reduction_count": proposal_count - len(full_atomic),
            "replay_mode": "full_cached_pool",
        }

    pool = []
    missing_groups = []
    for evidence_id, group in sorted(fusion_map.items()):
        if not isinstance(group, Mapping):
            continue
        member_ids = [str(item) for item in group.get("member_ids", [])]
        allowed_members = [
            item for item in member_ids
            if str((proposals.get(item) or {}).get("source") or "") in allowed
        ]
        if not allowed_members:
            continue
        canonical = str(group.get("canonical_proposal_id") or "")
        if canonical not in allowed_members:
            canonical = _canonical_member(allowed_members, proposals)
        proposal = proposals.get(canonical)
        if not proposal:
            missing_groups.append(str(evidence_id))
            continue
        member_sources = sorted({
            str((proposals.get(item) or {}).get("source") or "")
            for item in allowed_members if proposals.get(item)
        })
        source_evidence_ids = sorted({
            str((proposals.get(item) or {}).get("source_evidence_id") or "")
            for item in allowed_members
            if (proposals.get(item) or {}).get("source_evidence_id")
        })
        groundings = []
        for source in member_sources:
            for source_evidence_id in source_evidence_ids:
                original = source_evidence.get((source, source_evidence_id))
                if original:
                    groundings.extend(deepcopy(original.get("groundings") or []))
        pool.append(
            {
                "evidence_id": str(evidence_id),
                "text": str(proposal.get("text") or ""),
                "dimension": str(proposal.get("dimension") or ""),
                "proposed_by": member_sources,
                "evidence_type": str(proposal.get("evidence_type") or "VISUAL_FACT"),
                "metadata": {
                    "canonical_proposal_id": canonical,
                    "member_ids": allowed_members,
                    "source_evidence_ids": source_evidence_ids,
                    "groundings": groundings,
                },
            }
        )
    proposal_count = sum(
        str(item.get("source") or "") in allowed for item in proposals.values()
    )
    return pool, {
        "proposal_count": proposal_count,
        "reduction_count": proposal_count - len(pool),
        "missing_groups": missing_groups,
        "replay_mode": "restricted_cached_fusion",
    }


def _clauses(adjudication: Mapping[str, Any]) -> Dict[str, List[OptionClause]]:
    result = {}
    for answer, rows in (adjudication.get("clauses") or {}).items():
        result[str(answer)] = []
        for row in rows or []:
            if not isinstance(row, Mapping):
                continue
            try:
                logic = ClauseLogic(str(row.get("logic") or "ATOMIC"))
            except ValueError:
                logic = ClauseLogic.ATOMIC
            result[str(answer)].append(
                OptionClause(
                    clause_id=str(row.get("clause_id") or ""),
                    answer=str(row.get("answer") or answer),
                    text=str(row.get("text") or ""),
                    logic=logic,
                    source_start=int(row.get("source_start") or 0),
                    source_end=int(row.get("source_end") or 0),
                )
            )
    return result


def _semantics(adjudication: Mapping[str, Any]) -> QuestionSemantics:
    question = (adjudication.get("semantic_spec") or {}).get("question") or {}
    try:
        polarity = QueryPolarity(str(question.get("polarity") or "SELECT_TRUE"))
    except ValueError:
        polarity = QueryPolarity.SELECT_TRUE
    return QuestionSemantics(
        polarity=polarity,
        polarity_rule=str(question.get("polarity_rule") or "default_select_true"),
    )


def _subset_verdicts(
    adjudication: Mapping[str, Any],
    clauses: Mapping[str, Sequence[OptionClause]],
    available_ids: Set[str],
) -> Dict[str, Dict[str, Any]]:
    original = adjudication.get("clause_verdicts") or {}
    result = {}
    for option_clauses in clauses.values():
        for clause in option_clauses:
            payload = original.get(clause.clause_id)
            if not isinstance(payload, Mapping):
                result[clause.clause_id] = {
                    "clause_id": clause.clause_id,
                    "truth": "NEI",
                    "decisive_evidence_ids": [],
                    "opposing_evidence_ids": [],
                    "rejected_evidence": [],
                    "nei_reason": "SCHEMA_DOWNGRADE",
                    "diagnostics": ["missing_clause_verdict"],
                }
                continue
            copied = deepcopy(dict(payload))
            truth = str(copied.get("truth") or "NEI")
            decisive = [str(item) for item in copied.get("decisive_evidence_ids", [])]
            if truth in {"ENTAILED", "CONTRADICTED"} and (
                not decisive or not set(decisive).issubset(available_ids)
            ):
                result[clause.clause_id] = {
                    "clause_id": clause.clause_id,
                    "truth": "NEI",
                    "decisive_evidence_ids": [],
                    "opposing_evidence_ids": [],
                    "rejected_evidence": [],
                    "nei_reason": "SUBSET_EVIDENCE_REMOVED",
                    "diagnostics": ["subset_evidence_removed"],
                }
            else:
                result[clause.clause_id] = copied
    return result


def _with_special_e(
    candidate_ids: Set[str],
    clauses: Mapping[str, Sequence[OptionClause]],
    verdicts: Mapping[str, Any],
    semantics: QuestionSemantics,
    bundles: Dict[str, AnswerBundle],
) -> Set[str]:
    if "E" not in candidate_ids:
        return set()
    target = (
        ClauseTruth.CONTRADICTED
        if semantics.polarity is QueryPolarity.SELECT_TRUE
        else ClauseTruth.ENTAILED
    )
    opposite = (
        ClauseTruth.ENTAILED
        if target is ClauseTruth.CONTRADICTED
        else ClauseTruth.CONTRADICTED
    )
    statuses = {
        answer: _expression_truth(clauses.get(answer, ()), verdicts)
        for answer in "ABCD"
    }
    valid = all(status is target for status in statuses.values())
    grounded_invalid = [answer for answer, status in statuses.items() if status is opposite]
    bundles["E"] = AnswerBundle(
        answer="E",
        status=BundleStatus.FULL if valid else BundleStatus.INVALID,
        expression_truth=target if valid else ClauseTruth.NEI,
        special_rule_valid=valid,
        metadata={
            "task2_e_rule_valid": valid,
            "grounded_invalid": bool(grounded_invalid),
            "grounded_invalid_answers": grounded_invalid,
        },
    )
    return {"E"}


def _bundle_dict(bundle: AnswerBundle) -> Dict[str, Any]:
    return {
        "answer": bundle.answer,
        "status": bundle.status.value,
        "entailed_clause_ids": list(bundle.entailed_clause_ids),
        "contradicted_clause_ids": list(bundle.contradicted_clause_ids),
        "unknown_clause_ids": list(bundle.unknown_clause_ids),
        "evidence_ids": list(bundle.evidence_ids),
        "expression_truth": bundle.expression_truth.value,
        "special_rule_valid": bundle.special_rule_valid,
        "metadata": deepcopy(bundle.metadata),
    }


def _decision_dict(decision: CCEADecision) -> Dict[str, Any]:
    return {
        "status": decision.status.value,
        "final_answer": decision.final_answer,
        "evidence_status": decision.evidence_status.value,
        "forced_choice_used": decision.forced_choice_used,
        "tied_answers": list(decision.tied_answers),
        "diagnostics": deepcopy(decision.diagnostics),
    }


def _audit_trace(row: Mapping[str, Any]) -> Dict[str, Any]:
    adjudication = row.get("adjudication") or {}
    audit_loop = adjudication.get("audit_loop")
    if not isinstance(audit_loop, Mapping):
        return {
            "available": False,
            "scope": "original_full_trace",
        }
    triggered = bool(audit_loop.get("retry_triggered"))
    grounded_all_invalid = bool(adjudication.get("grounded_all_invalid"))
    return {
        "available": True,
        "scope": "original_full_trace",
        "triggered": triggered,
        "round_count": int(audit_loop.get("round_count") or 1),
        "recovered": bool(triggered and not grounded_all_invalid),
        "termination_reason": str(audit_loop.get("termination_reason") or ""),
    }


def _force_singleton(decision: CCEADecision) -> None:
    if decision.final_answer is not None or len(decision.tied_answers) != 1:
        return
    decision.status = DecisionStatus.RESOLVED_BY_FORCED_CHOICE
    decision.evidence_status = DecisionStatus.UNRESOLVED
    decision.final_answer = decision.tied_answers[0]
    decision.forced_choice_used = True
    decision.diagnostics["trace_only_forced_singleton"] = True


def replay_row(
    row: Mapping[str, Any],
    candidate_sources: Sequence[str],
    evidence_sources: Sequence[str],
) -> Dict[str, Any]:
    candidate_answers, candidate_ids = candidate_view(row, candidate_sources)
    adjudication = row.get("adjudication") or {}
    full_cached = (
        set(candidate_sources) == set(SOURCES)
        and set(evidence_sources) == set(SOURCES)
    )
    evidence, evidence_diagnostics = restricted_evidence(row, evidence_sources)
    available_ids = {str(item.get("evidence_id")) for item in evidence}
    clauses = _clauses(adjudication)
    semantics = _semantics(adjudication)

    if full_cached:
        bundles = deepcopy(adjudication.get("bundles") or {})
        verdicts = deepcopy(adjudication.get("clause_verdicts") or {})
        decision = deepcopy(row.get("decision") or {})
        replay_mode = "full_cached_result"
    else:
        verdicts = _subset_verdicts(adjudication, clauses, available_ids)
        typed_bundles = build_answer_bundles(
            candidate_ids, clauses, verdicts, semantics=semantics
        )
        special_ids = _with_special_e(
            candidate_ids, clauses, verdicts, semantics, typed_bundles
        )
        decision_object = select_by_evidence(
            typed_bundles,
            proposed_answers=candidate_ids,
            special_candidate_ids=special_ids,
        )
        _force_singleton(decision_object)
        bundles = {
            answer: _bundle_dict(bundle)
            for answer, bundle in typed_bundles.items()
        }
        decision = _decision_dict(decision_object)
        replay_mode = "conservative_trace_only"

    gold = row.get("gold_answer") or {}
    gold_answer = str(gold.get("option_id") or gold.get("answer_id") or "").upper()
    final_answer = decision.get("final_answer")
    coverage = int(bool(gold_answer) and gold_answer in candidate_ids)
    accuracy = int(bool(final_answer) and final_answer == gold_answer)
    active_answers = {answer for answer in candidate_answers.values() if answer}
    correct_sources = [
        source for source, answer in candidate_answers.items()
        if answer == gold_answer
    ]
    return {
        "sample_id": str(row.get("sample_id") or ""),
        "candidate_sources": list(candidate_sources),
        "evidence_sources": list(evidence_sources),
        "candidate_answers": candidate_answers,
        "candidate_set": sorted(candidate_ids),
        "candidate_count": len(candidate_ids),
        "gold_answer": gold_answer,
        "final_answer": final_answer,
        "coverage": coverage,
        "accuracy": accuracy,
        "selection_regret": coverage - accuracy,
        "candidate_complementarity": int(
            coverage and bool(correct_sources) and len(active_answers) > 1
        ),
        "candidate_disagreement": int(len(active_answers) > 1),
        "decision": decision,
        "bundles": bundles,
        "clause_verdicts": verdicts,
        "evidence_pool": evidence,
        "evidence_diagnostics": evidence_diagnostics,
        "audit_trace": _audit_trace(row),
        "replay_mode": replay_mode,
        "full_cached_replay": full_cached,
    }


def _rate(value: int, total: int) -> float:
    return value / total if total else 0.0


def summarize_subset(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    total = len(rows)
    counts = {
        "coverage": sum(int(row.get("coverage", 0)) for row in rows),
        "accuracy": sum(int(row.get("accuracy", 0)) for row in rows),
        "selection_regret": sum(int(row.get("selection_regret", 0)) for row in rows),
        "candidate_complementarity": sum(int(row.get("candidate_complementarity", 0)) for row in rows),
        "candidate_disagreement": sum(int(row.get("candidate_disagreement", 0)) for row in rows),
        "evidence_resolved": 0,
        "evidence_resolved_correct": 0,
        "forced_choice": 0,
        "forced_choice_correct": 0,
        "contrastive": 0,
        "unresolved": 0,
        "audit_triggered": 0,
        "audit_recovered": 0,
        "audit_extra_rounds": 0,
    }
    bundle_statuses: Dict[str, int] = {}
    clause_truths: Dict[str, int] = {}
    schema_downgrades = 0
    proposals = 0
    atomic = 0
    audit_available = 0
    for row in rows:
        decision = row.get("decision") or {}
        status = str(decision.get("status") or "")
        if status in {"RESOLVED_BY_EVIDENCE", "RESOLVED_BY_SPECIAL_RULE"}:
            counts["evidence_resolved"] += 1
            counts["evidence_resolved_correct"] += int(row.get("accuracy", 0))
        if decision.get("forced_choice_used"):
            counts["forced_choice"] += 1
            counts["forced_choice_correct"] += int(row.get("accuracy", 0))
        if status == "RESOLVED_BY_CONTRASTIVE":
            counts["contrastive"] += 1
        if status == "UNRESOLVED":
            counts["unresolved"] += 1
        for bundle in (row.get("bundles") or {}).values():
            value = str(bundle.get("status") or "")
            bundle_statuses[value] = bundle_statuses.get(value, 0) + 1
        for verdict in (row.get("clause_verdicts") or {}).values():
            value = str(verdict.get("truth") or "NEI")
            clause_truths[value] = clause_truths.get(value, 0) + 1
            if (
                str(verdict.get("nei_reason") or "") == "SCHEMA_DOWNGRADE"
                or any(
                    "SCHEMA_DOWNGRADE" in str(item)
                    for item in verdict.get("diagnostics") or []
                )
            ):
                schema_downgrades += 1
        diagnostics = row.get("evidence_diagnostics") or {}
        proposals += int(diagnostics.get("proposal_count", 0))
        atomic += len(row.get("evidence_pool") or [])
        audit = row.get("audit_trace") or {}
        if audit.get("available"):
            audit_available += 1
            counts["audit_triggered"] += int(bool(audit.get("triggered")))
            counts["audit_recovered"] += int(bool(audit.get("recovered")))
            counts["audit_extra_rounds"] += max(
                int(audit.get("round_count") or 1) - 1, 0
            )
    coverage = _rate(counts["coverage"], total)
    accuracy = _rate(counts["accuracy"], total)
    selection_regret = _rate(counts["selection_regret"], total)
    return {
        "sample_count": total,
        "coverage_count": counts["coverage"],
        "accuracy_count": counts["accuracy"],
        "selection_regret_count": counts["selection_regret"],
        "coverage": coverage,
        "candidate_oracle": coverage,
        "accuracy": accuracy,
        "selection_regret": selection_regret,
        "oracle_gap": selection_regret,
        "candidate_oracle_count": counts["coverage"],
        "oracle_gap_count": counts["selection_regret"],
        "candidate_complementarity": _rate(counts["candidate_complementarity"], total),
        "candidate_disagreement": _rate(counts["candidate_disagreement"], total),
        "average_candidate_count": statistics.mean(
            [float(row.get("candidate_count", 0)) for row in rows]
        ) if rows else 0.0,
        "evidence_resolved_count": counts["evidence_resolved"],
        "evidence_resolved_accuracy": (
            counts["evidence_resolved_correct"] / counts["evidence_resolved"]
            if counts["evidence_resolved"] else None
        ),
        "forced_choice_count": counts["forced_choice"],
        "forced_choice_accuracy": (
            counts["forced_choice_correct"] / counts["forced_choice"]
            if counts["forced_choice"] else None
        ),
        "contrastive_count": counts["contrastive"],
        "unresolved_count": counts["unresolved"],
        "bundle_statuses": bundle_statuses,
        "clause_truths": clause_truths,
        "clause_schema_downgrades": schema_downgrades,
        "evidence_proposal_count": proposals,
        "atomic_evidence_count": atomic,
        "evidence_reduction_rate": (proposals - atomic) / proposals if proposals else 0.0,
        "audit_metric_available": bool(audit_available == total and total),
        "audit_metric_scope": "original_full_trace_not_subset_recomputed",
        "audit_trigger_count": counts["audit_triggered"],
        "audit_recovery_count": counts["audit_recovered"],
        "audit_extra_round_count": counts["audit_extra_rounds"],
    }


def _mean(summaries: Sequence[Mapping[str, Any]], key: str) -> float:
    return statistics.mean(float(item.get(key, 0)) for item in summaries) if summaries else 0.0


def _std(summaries: Sequence[Mapping[str, Any]], key: str) -> float:
    values = [float(item.get(key, 0)) for item in summaries]
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _bootstrap_ci(
    summaries: Sequence[Mapping[str, Any]],
    key: str,
    *,
    seed: int = 13,
    repetitions: int = 10000,
) -> List[float]:
    values = [float(item.get(key, 0)) for item in summaries]
    if not values:
        return [0.0, 0.0]
    if len(values) == 1:
        return [values[0], values[0]]
    import random

    random_state = random.Random(seed)
    sample_count = len(values)
    means = []
    for _ in range(repetitions):
        means.append(
            sum(values[random_state.randrange(sample_count)] for _ in values)
            / sample_count
        )
    means.sort()
    low = means[int(0.025 * (repetitions - 1))]
    high = means[int(0.975 * (repetitions - 1))]
    return [low, high]


def aggregate_subsets(
    subset_summaries: Mapping[str, Mapping[str, Any]],
    manifest: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    grouped: Dict[str, List[Mapping[str, Any]]] = {}
    for item in manifest:
        grouped.setdefault(item["config"], []).append(
            subset_summaries[item["subset_id"]]
        )
    result = {}
    rate_keys = (
        "coverage", "candidate_oracle", "accuracy", "selection_regret", "oracle_gap",
        "candidate_complementarity", "candidate_disagreement",
        "evidence_reduction_rate",
    )
    for config, summaries in grouped.items():
        total = sum(int(item["sample_count"]) for item in summaries)
        result[config] = {
            "subset_count": len(summaries),
            "macro": {key: _mean(summaries, key) for key in rate_keys},
            "macro_std": {key: _std(summaries, key) for key in rate_keys},
            "macro_min": {
                key: min(float(item.get(key, 0)) for item in summaries)
                for key in rate_keys
            },
            "macro_max": {
                key: max(float(item.get(key, 0)) for item in summaries)
                for key in rate_keys
            },
            "macro_ci95": {
                key: _bootstrap_ci(summaries, key)
                for key in rate_keys
            },
            "micro": {
                "sample_count": total,
                "coverage": sum(item["coverage_count"] for item in summaries) / total,
                "candidate_oracle": sum(
                    item["candidate_oracle_count"] for item in summaries
                ) / total,
                "accuracy": sum(item["accuracy_count"] for item in summaries) / total,
                "selection_regret": sum(item["selection_regret_count"] for item in summaries) / total,
                "oracle_gap": sum(item["oracle_gap_count"] for item in summaries) / total,
            },
            "audit": {
                "available": all(
                    bool(item.get("audit_metric_available")) for item in summaries
                ),
                "scope": "original_full_trace_not_subset_recomputed",
                "trigger_count": sum(
                    int(item.get("audit_trigger_count", 0)) for item in summaries
                ) // len(summaries),
                "recovery_count": sum(
                    int(item.get("audit_recovery_count", 0)) for item in summaries
                ) // len(summaries),
            },
            "subsets": summaries,
        }
    return {
        "experiment": "ccea_dual_axis_coverage_selection_regret",
        "replay_mode": "conservative_trace_only_replay",
        "k_E_zero_evaluated": False,
        "subset_count": len(manifest),
        "sample_count": 100,
        "bootstrap_seed": 13,
        "bootstrap_repetitions": 10000,
        "audit_metric_availability": {
            "subset_recomputed": False,
            "original_trace_reused": True,
            "scope": "original_full_trace_not_subset_recomputed",
            "note": (
                "Trace-only replay cannot establish new audit triggers or "
                "recoveries for restricted C/E subsets."
            ),
        },
        "configs": result,
    }


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = [
        "subset_id", "config", "k_c", "k_E", "candidate_sources",
        "evidence_sources", "coverage", "accuracy", "selection_regret",
        "candidate_oracle", "oracle_gap",
        "candidate_disagreement", "evidence_resolved_count",
        "forced_choice_count", "unresolved_count", "clause_schema_downgrades",
        "audit_trigger_count", "audit_recovery_count",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)


def write_reports(
    out_dir: Path,
    manifest: Sequence[Mapping[str, Any]],
    summaries: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    aggregate = aggregate_subsets(summaries, manifest)
    write_json(out_dir / "triangular_results.json", aggregate)
    flat = []
    for item in manifest:
        summary = summaries[item["subset_id"]]
        flat.append({
            **item,
            **{key: summary[key] for key in (
                "coverage", "accuracy", "selection_regret",
                "candidate_oracle", "oracle_gap",
                "candidate_disagreement", "evidence_resolved_count",
                "forced_choice_count", "unresolved_count",
                "clause_schema_downgrades", "audit_trigger_count",
                "audit_recovery_count",
            )},
            "candidate_sources": "+".join(item["candidate_sources"]),
            "evidence_sources": "+".join(item["evidence_sources"]),
        })
    write_csv(out_dir / "triangular_results.csv", flat)
    write_csv(out_dir / "candidate_axis.csv", [row for row in flat if row["k_E"] == 1])
    write_csv(out_dir / "evidence_axis.csv", [row for row in flat if row["k_c"] == 3])

    lines = [
        "# CCEA Dual-Axis Trace-Only Replay",
        "",
        "本报告是 `704cc11` 的 conservative trace-only replay，不是新的 VLM Clause Verifier 实验。",
        "不评估 `k_E=0`；全部 19 个合法 `E ⊆ C` 子集均被遍历。",
        "",
        "| 配置 | 子集数 | Macro Coverage | Macro Accuracy | Macro Selection Regret | Micro Accuracy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for config in ("k1_e1", "k2_e1", "k2_e2", "k3_e1", "k3_e2", "k3_e3"):
        value = aggregate["configs"][config]
        macro = value["macro"]
        lines.append(
            f"| `{config}` | {value['subset_count']} | {macro['coverage']:.2%} | "
            f"{macro['accuracy']:.2%} | {macro['selection_regret']:.2%} | "
            f"{value['micro']['accuracy']:.2%} |"
        )
    lines.extend([
        "",
        "## Macro Uncertainty",
        "",
        "| 配置 | Coverage mean | min-max | SD | 95% CI | Accuracy mean | min-max | SD | 95% CI | Regret mean | 95% CI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for config in ("k1_e1", "k2_e1", "k2_e2", "k3_e1", "k3_e2", "k3_e3"):
        value = aggregate["configs"][config]
        macro = value["macro"]
        minimum = value["macro_min"]
        maximum = value["macro_max"]
        deviation = value["macro_std"]
        interval = value["macro_ci95"]
        lines.append(
            f"| `{config}` | {macro['coverage']:.2%} | "
            f"{minimum['coverage']:.2%}-{maximum['coverage']:.2%} | "
            f"{deviation['coverage']:.2%} | "
            f"{interval['coverage'][0]:.2%}-{interval['coverage'][1]:.2%} | "
            f"{macro['accuracy']:.2%} | "
            f"{minimum['accuracy']:.2%}-{maximum['accuracy']:.2%} | "
            f"{deviation['accuracy']:.2%} | "
            f"{interval['accuracy'][0]:.2%}-{interval['accuracy'][1]:.2%} | "
            f"{macro['selection_regret']:.2%} | "
            f"{interval['selection_regret'][0]:.2%}-"
            f"{interval['selection_regret'][1]:.2%} |"
        )
    lines.extend([
        "",
        "## Candidate Axis",
        "",
        "固定 `k_E=1`，比较 `k_c=1,2,3`，观察 Coverage。",
        "",
        "## Evidence Axis",
        "",
        "固定 `k_c=3`，比较 `k_E=1,2,3`，观察 Selection Regret。",
        "",
        "## Uncertainty And Audit Scope",
        "",
        "Macro 结果报告子集间标准差、最小值、最大值和 seed=13 的 95% bootstrap CI。",
        "Candidate Oracle 等于 Coverage；Oracle Gap 等于 Coverage - Accuracy。",
        "Audit 指标仅复用完整 trace 的原始记录，未对每个受限 C/E 子集重新触发 Audit Loop。",
        "因此 Evidence Axis 的正式 Audit 结论需要 Clause Verifier formal re-run。",
        "",
        "## Replay Limitations",
        "",
        "- 缺失 decisive Evidence 的非 NEI Verdict 保守降为 `NEI`。",
        "- 非完整配置不调用 Contrastive/Strict VLM；多候选未决时保留 `UNRESOLVED`。",
        "- `(3,3)` 直接使用完整缓存的 Bundle、Verdict 和 Decision，作为 sanity check。",
        "- 正式结论需要恢复原图并重新调用 Clause Verifier。",
    ])
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return aggregate


def run(trace_path: Path, out_dir: Path) -> Dict[str, Any]:
    rows = load_jsonl(trace_path)
    if len(rows) != 100:
        raise ValueError(f"expected 100 trace rows, found {len(rows)}")
    manifest = source_subsets()
    if len(manifest) != 19:
        raise AssertionError(f"expected 19 subsets, found {len(manifest)}")
    out_dir.mkdir(parents=True, exist_ok=False)
    subset_dir = out_dir / "subset_traces"
    subset_dir.mkdir()
    write_json(out_dir / "run_status.json", {"status": "RUNNING"})
    write_json(out_dir / "subset_manifest.json", manifest)
    summaries = {}
    for item in manifest:
        replayed = [
            replay_row(row, item["candidate_sources"], item["evidence_sources"])
            for row in rows
        ]
        write_jsonl(subset_dir / f"{item['subset_id']}.jsonl", replayed)
        summaries[item["subset_id"]] = summarize_subset(replayed)
    aggregate = write_reports(out_dir, manifest, summaries)
    write_json(
        out_dir / "run_status.json",
        {
            "status": "COMPLETE",
            "trace": str(trace_path),
            "trace_rows": len(rows),
            "subset_count": len(manifest),
            "sample_replays": len(rows) * len(manifest),
            "replay_mode": "conservative_trace_only_replay",
        },
    )
    return aggregate


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run(args.trace, args.out_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
