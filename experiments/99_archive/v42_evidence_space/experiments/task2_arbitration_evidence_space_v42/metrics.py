from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, Tuple

from pcb_aha.contracts import BundleStatus, ClauseStatus, QueryPolarity


@dataclass(frozen=True)
class CandidateVerdict:
    source: str
    answer: str
    bundle_status: BundleStatus
    proposition_status: ClauseStatus | None
    e_gate_valid: bool = False
    e_gate_explicit_disproof: bool = False

    def __post_init__(self) -> None:
        if self.e_gate_valid and self.e_gate_explicit_disproof:
            raise ValueError(
                "e_gate_valid and e_gate_explicit_disproof are mutually exclusive"
            )
        if self.answer != "E" and (
            self.e_gate_valid or self.e_gate_explicit_disproof
        ):
            raise ValueError("non-E verdicts cannot set E-gate flags")
        if self.answer == "E":
            if self.bundle_status not in {
                BundleStatus.FULL,
                BundleStatus.INVALID,
            }:
                raise ValueError("E verdict bundle must be FULL or INVALID")
            if (
                self.bundle_status is BundleStatus.FULL
            ) != self.e_gate_valid:
                raise ValueError(
                    "E FULL bundle status must match e_gate_valid"
                )
        if (
            self.e_gate_explicit_disproof
            and self.bundle_status is not BundleStatus.INVALID
        ):
            raise ValueError("explicit E disproof requires an INVALID bundle")


@dataclass(frozen=True)
class AblationCase:
    sample_id: str
    gold_answer: str
    final_answer: str | None
    query_mode: QueryPolarity
    candidate_answers: tuple[tuple[str, str], ...]
    candidate_verdicts: tuple[CandidateVerdict, ...]
    unresolved: bool = False
    infrastructure_failure: bool = False

    def __post_init__(self) -> None:
        candidate_sources = [source for source, _ in self.candidate_answers]
        if len(candidate_sources) != len(set(candidate_sources)):
            raise ValueError("candidate source names must be unique")

        verdict_keys = [
            (verdict.source, verdict.answer)
            for verdict in self.candidate_verdicts
        ]
        if len(verdict_keys) != len(set(verdict_keys)):
            raise ValueError("candidate verdict keys must be unique")
        if set(self.candidate_answers) != set(verdict_keys):
            raise ValueError("candidate verdicts must match candidate answers")
        if (self.final_answer is None) != self.unresolved:
            raise ValueError("final_answer must be None exactly when unresolved")
        if self.infrastructure_failure and not self.unresolved:
            raise ValueError("infrastructure_failure requires unresolved")


@dataclass(frozen=True)
class AblationMetrics:
    total: int
    final_correct_count: int
    final_accuracy: float
    candidate_oracle_count: int
    candidate_oracle_accuracy: float
    selection_regret_count: int
    selection_regret_rate: float
    selection_regret_total_rate: float
    wrong_candidate_count: int
    wrong_candidate_refutation_count: int
    wrong_candidate_refutation_rate: float
    wrong_e_candidate_count: int
    e_gate_rejection_count: int
    e_gate_rejection_rate: float
    e_gate_explicit_disproof_count: int
    e_gate_explicit_disproof_rate: float
    unresolved_count: int
    infrastructure_failure_count: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def explicit_counterevidence(
    query_mode: QueryPolarity,
    verdict: CandidateVerdict,
) -> bool:
    if verdict.answer == "E" or verdict.bundle_status is not BundleStatus.INVALID:
        return False
    if query_mode is QueryPolarity.SELECT_TRUE:
        return verdict.proposition_status is ClauseStatus.REFUTES
    if query_mode is QueryPolarity.SELECT_FALSE:
        return verdict.proposition_status is ClauseStatus.SUPPORTS
    return False


def _is_correct(row: AblationCase) -> bool:
    return not row.unresolved and row.final_answer == row.gold_answer


def _matching_verdicts(
    row: AblationCase,
    source: str,
    answer: str,
) -> Tuple[CandidateVerdict, ...]:
    return tuple(
        verdict
        for verdict in row.candidate_verdicts
        if verdict.source == source and verdict.answer == answer
    )


def _validate_unique_sample_ids(
    rows: Iterable[AblationCase],
    context: str = "cases",
) -> None:
    seen = set()
    for row in rows:
        if row.sample_id in seen:
            raise ValueError(
                f"{context} has duplicate sample_id: {row.sample_id}"
            )
        seen.add(row.sample_id)


def summarize_cases(cases: Iterable[AblationCase]) -> AblationMetrics:
    rows = list(cases)
    _validate_unique_sample_ids(rows)
    total = len(rows)
    final_correct_count = sum(_is_correct(row) for row in rows)
    candidate_oracle_count = 0
    selection_regret_count = 0
    wrong_candidate_count = 0
    wrong_candidate_refutation_count = 0
    wrong_e_candidate_count = 0
    e_gate_rejection_count = 0
    e_gate_explicit_disproof_count = 0

    for row in rows:
        oracle_available = any(
            answer == row.gold_answer
            for _, answer in row.candidate_answers
        )
        candidate_oracle_count += int(oracle_available)
        selection_regret_count += int(oracle_available and not _is_correct(row))

        for source, answer in row.candidate_answers:
            if answer == row.gold_answer:
                continue
            matching_verdicts = _matching_verdicts(row, source, answer)
            if answer == "E":
                wrong_e_candidate_count += 1
                e_gate_rejection_count += int(any(
                    candidate.bundle_status is BundleStatus.INVALID
                    and not candidate.e_gate_valid
                    for candidate in matching_verdicts
                ))
                e_gate_explicit_disproof_count += int(any(
                    candidate.e_gate_explicit_disproof
                    for candidate in matching_verdicts
                ))
                continue

            wrong_candidate_count += 1
            wrong_candidate_refutation_count += int(any(
                explicit_counterevidence(row.query_mode, candidate)
                for candidate in matching_verdicts
            ))

    return AblationMetrics(
        total=total,
        final_correct_count=final_correct_count,
        final_accuracy=final_correct_count / total if total else 0.0,
        candidate_oracle_count=candidate_oracle_count,
        candidate_oracle_accuracy=(
            candidate_oracle_count / total if total else 0.0
        ),
        selection_regret_count=selection_regret_count,
        selection_regret_rate=(
            selection_regret_count / candidate_oracle_count
            if candidate_oracle_count else 0.0
        ),
        selection_regret_total_rate=(
            selection_regret_count / total if total else 0.0
        ),
        wrong_candidate_count=wrong_candidate_count,
        wrong_candidate_refutation_count=wrong_candidate_refutation_count,
        wrong_candidate_refutation_rate=(
            wrong_candidate_refutation_count / wrong_candidate_count
            if wrong_candidate_count else 0.0
        ),
        wrong_e_candidate_count=wrong_e_candidate_count,
        e_gate_rejection_count=e_gate_rejection_count,
        e_gate_rejection_rate=(
            e_gate_rejection_count / wrong_e_candidate_count
            if wrong_e_candidate_count else 0.0
        ),
        e_gate_explicit_disproof_count=e_gate_explicit_disproof_count,
        e_gate_explicit_disproof_rate=(
            e_gate_explicit_disproof_count / wrong_e_candidate_count
            if wrong_e_candidate_count else 0.0
        ),
        unresolved_count=sum(row.unresolved for row in rows),
        infrastructure_failure_count=sum(
            row.infrastructure_failure for row in rows
        ),
    )


def compare_conditions(
    shared_cases: Iterable[AblationCase],
    private_cases: Iterable[AblationCase],
) -> Dict[str, Any]:
    shared_rows = list(shared_cases)
    private_rows = list(private_cases)
    _validate_unique_sample_ids(shared_rows, "shared condition")
    _validate_unique_sample_ids(private_rows, "private condition")
    if len(shared_rows) != len(private_rows):
        raise ValueError("condition case counts differ")

    for shared, private in zip(shared_rows, private_rows):
        if shared.sample_id != private.sample_id:
            raise ValueError("condition sample order or IDs differ")
        if shared.gold_answer != private.gold_answer:
            raise ValueError(
                f"condition gold answers differ for {shared.sample_id}"
            )
        if shared.query_mode is not private.query_mode:
            raise ValueError(
                f"condition query modes differ for {shared.sample_id}"
            )
        if shared.candidate_answers != private.candidate_answers:
            raise ValueError(
                f"condition candidate answers differ for {shared.sample_id}"
            )

    shared_metrics = summarize_cases(shared_rows).to_dict()
    private_metrics = summarize_cases(private_rows).to_dict()
    deltas = {
        name: private_metrics[name] - shared_metrics[name]
        for name in shared_metrics
    }
    paired_outcomes = {
        "both_correct": 0,
        "shared_only_correct": 0,
        "private_only_correct": 0,
        "both_wrong": 0,
    }
    per_case = []
    for shared, private in zip(shared_rows, private_rows):
        shared_correct = _is_correct(shared)
        private_correct = _is_correct(private)
        if shared_correct and private_correct:
            paired_outcomes["both_correct"] += 1
        elif shared_correct:
            paired_outcomes["shared_only_correct"] += 1
        elif private_correct:
            paired_outcomes["private_only_correct"] += 1
        else:
            paired_outcomes["both_wrong"] += 1
        per_case.append({
            "sample_id": shared.sample_id,
            "gold_answer": shared.gold_answer,
            "shared_final_answer": shared.final_answer,
            "private_final_answer": private.final_answer,
            "shared_correct": shared_correct,
            "private_correct": private_correct,
        })

    return {
        "shared": shared_metrics,
        "private": private_metrics,
        "delta_private_minus_shared": deltas,
        "paired_outcomes": paired_outcomes,
        "per_case": per_case,
    }
