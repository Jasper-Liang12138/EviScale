"""Reporting helpers for the CCEA evidence-sharing ablation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summarize_condition(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    total = len(rows)
    covered = sum(int(row.get("coverage") or 0) for row in rows)
    correct = sum(int(row.get("accuracy") or 0) for row in rows)
    regret = sum(int(row.get("selection_regret") or 0) for row in rows)
    conflicts = [row for row in rows if row.get("candidate_disagreement")]
    covered_conflicts = [row for row in conflicts if row.get("coverage")]
    conflict_correct = sum(int(row.get("accuracy") or 0) for row in conflicts)
    covered_conflict_correct = sum(
        int(row.get("accuracy") or 0) for row in covered_conflicts
    )
    forced = sum(
        bool((row.get("decision") or {}).get("forced_choice_used"))
        for row in rows
    )
    return {
        "sample_count": total,
        "coverage_count": covered,
        "correct_count": correct,
        "selection_regret_count": regret,
        "coverage": _ratio(covered, total),
        "accuracy": _ratio(correct, total),
        "selection_regret": _ratio(regret, total),
        "conditional_selection_accuracy": _ratio(correct, covered),
        "conflict_count": len(conflicts),
        "conflict_correct_count": conflict_correct,
        "conflict_resolution_accuracy": _ratio(
            conflict_correct, len(conflicts)
        ),
        "covered_conflict_count": len(covered_conflicts),
        "covered_conflict_correct_count": covered_conflict_correct,
        "covered_conflict_resolution_accuracy": _ratio(
            covered_conflict_correct, len(covered_conflicts)
        ),
        "forced_choice_count": forced,
    }


def _paired_rows(
    first: Sequence[Mapping[str, Any]],
    second: Sequence[Mapping[str, Any]],
) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    first_by_id = {str(row["sample_id"]): row for row in first}
    second_by_id = {str(row["sample_id"]): row for row in second}
    if first_by_id.keys() != second_by_id.keys():
        missing_first = sorted(second_by_id.keys() - first_by_id.keys())
        missing_second = sorted(first_by_id.keys() - second_by_id.keys())
        raise ValueError(
            "paired conditions have different samples: "
            f"missing_first={missing_first}, missing_second={missing_second}"
        )
    return [
        (first_by_id[sample_id], second_by_id[sample_id])
        for sample_id in sorted(first_by_id)
    ]


def _mcnemar_exact_p(correct_to_wrong: int, wrong_to_correct: int) -> float:
    discordant = correct_to_wrong + wrong_to_correct
    if not discordant:
        return 1.0
    lower = min(correct_to_wrong, wrong_to_correct)
    probability = sum(
        math.comb(discordant, index)
        for index in range(lower + 1)
    ) / (2 ** discordant)
    return min(1.0, 2.0 * probability)


def paired_transition(
    first: Sequence[Mapping[str, Any]],
    second: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    counts = {
        "correct_to_correct": 0,
        "correct_to_wrong": 0,
        "wrong_to_correct": 0,
        "wrong_to_wrong": 0,
    }
    for before, after in _paired_rows(first, second):
        before_correct = bool(before.get("accuracy"))
        after_correct = bool(after.get("accuracy"))
        if before_correct and after_correct:
            counts["correct_to_correct"] += 1
        elif before_correct:
            counts["correct_to_wrong"] += 1
        elif after_correct:
            counts["wrong_to_correct"] += 1
        else:
            counts["wrong_to_wrong"] += 1
    counts["mcnemar_exact_p"] = _mcnemar_exact_p(
        counts["correct_to_wrong"], counts["wrong_to_correct"]
    )
    return counts


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def paired_bootstrap_difference(
    first,
    second,
    key,
    *,
    repetitions=10000,
    seed=13,
):
    pairs = _paired_rows(first, second)
    if not pairs:
        raise ValueError("paired bootstrap requires at least one sample")
    differences = [
        float(after.get(key) or 0) - float(before.get(key) or 0)
        for before, after in pairs
    ]
    observed = sum(differences) / len(differences)
    randomizer = random.Random(seed)
    estimates = []
    for _ in range(repetitions):
        estimates.append(
            sum(
                differences[randomizer.randrange(len(differences))]
                for _ in differences
            )
            / len(differences)
        )
    return {
        "difference": observed,
        "ci_low": _percentile(estimates, 0.025),
        "ci_high": _percentile(estimates, 0.975),
        "repetitions": repetitions,
        "seed": seed,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError(f"JSONL row is not an object: {path}")
        rows.append(payload)
    return rows


def _last_by_sample(path: Path) -> list[dict[str, Any]]:
    output = {}
    for row in _read_jsonl(path):
        sample_id = str(row.get("sample_id") or "")
        if sample_id:
            output[sample_id] = row
    return [output[sample_id] for sample_id in sorted(output)]


def _gold_answer(row: Mapping[str, Any]) -> str:
    gold = row.get("gold_answer") or {}
    return str(gold.get("option_id") or gold.get("answer_id") or "").upper()


def _candidate_set(row: Mapping[str, Any]) -> set[str]:
    output = set()
    for source in ("baseline", "raw", "skill"):
        hypothesis = (row.get("hypotheses") or {}).get(source) or {}
        if hypothesis.get("abstain"):
            continue
        answer = hypothesis.get("locked_answer")
        if isinstance(answer, Mapping):
            value = answer.get("option_id") or answer.get("answer_id")
        else:
            value = answer
        normalized = str(value or "").strip().upper()
        if normalized:
            output.add(normalized)
    return output


def shared_condition_row(row: Mapping[str, Any]) -> dict[str, Any]:
    decision = dict(row.get("decision") or {})
    final_answer = decision.get("final_answer")
    candidates = _candidate_set(row)
    gold = _gold_answer(row)
    coverage = int(bool(gold) and gold in candidates)
    accuracy = int(bool(final_answer) and final_answer == gold)
    return {
        "sample_id": str(row.get("sample_id") or ""),
        "candidate_set": sorted(candidates),
        "gold_answer": gold,
        "final_answer": final_answer,
        "coverage": coverage,
        "accuracy": accuracy,
        "selection_regret": coverage - accuracy,
        "decision": decision,
        "bundles": dict((row.get("adjudication") or {}).get("bundles") or {}),
        "clause_verdicts": dict(
            (row.get("adjudication") or {}).get("clause_verdicts") or {}
        ),
        "evidence_pool": list(
            (row.get("adjudication") or {}).get("atomic_evidence") or []
        ),
        "replay_mode": "full_cached_shared_result",
    }


def attach_metrics(
    condition_rows: Sequence[Mapping[str, Any]],
    source_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    source_by_id = {
        str(row.get("sample_id") or ""): row for row in source_rows
    }
    output = []
    for condition in condition_rows:
        sample_id = str(condition.get("sample_id") or "")
        source = source_by_id.get(sample_id)
        if source is None:
            raise ValueError(f"condition sample absent from source trace: {sample_id}")
        gold = _gold_answer(source)
        candidates = _candidate_set(source)
        final_answer = str(condition.get("final_answer") or "").upper()
        coverage = int(bool(gold) and gold in candidates)
        accuracy = int(bool(final_answer) and final_answer == gold)
        if accuracy > coverage:
            raise ValueError(f"final answer escaped frozen candidates: {sample_id}")
        output.append(
            {
                **dict(condition),
                "gold_answer": gold,
                "coverage": coverage,
                "accuracy": accuracy,
                "selection_regret": coverage - accuracy,
                "candidate_disagreement": len(candidates) > 1,
            }
        )
    return output


def _accuracy(rows: Sequence[Mapping[str, Any]]) -> float | None:
    return _ratio(
        sum(int(row.get("accuracy") or 0) for row in rows),
        len(rows),
    )


def condition_diagnostics(
    name: str,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {}
    if name == "answer_only":
        vote_rows = [
            (row.get("decision") or {}).get("diagnostics") or {}
            for row in rows
        ]
        compliance = [
            row.get("majority_compliant")
            for row in vote_rows
            if row.get("majority_compliant") is not None
        ]
        unanimous = [
            row for row, vote in zip(rows, vote_rows) if vote.get("unanimous")
        ]
        disagreement = [row for row in rows if row.get("candidate_disagreement")]
        tie_answers = Counter(
            str(row.get("final_answer") or "")
            for row, vote in zip(rows, vote_rows)
            if vote.get("no_majority")
        )
        diagnostics.update({
            "unique_majority_count": len(compliance),
            "majority_compliance_count": sum(bool(value) for value in compliance),
            "majority_compliance": _ratio(
                sum(bool(value) for value in compliance), len(compliance)
            ),
            "no_majority_count": sum(
                bool(row.get("no_majority")) for row in vote_rows
            ),
            "unanimous_count": len(unanimous),
            "unanimous_accuracy": _accuracy(unanimous),
            "disagreement_accuracy": _accuracy(disagreement),
            "tie_selection_distribution": dict(sorted(tie_answers.items())),
        })
    if name == "private_evidence":
        selected_statuses = Counter(
            str((row.get("decision") or {}).get("selected_status") or "")
            for row in rows
        )
        resolved = [
            row for row in rows
            if str((row.get("decision") or {}).get("selected_status") or "")
            in {"FULL", "PARTIAL"}
        ]
        source_statuses = Counter(
            str(record.get("status") or "")
            for row in rows
            for record in row.get("source_records", [])
        )
        clause_truth = Counter(
            str(verdict.get("truth") or "")
            for row in rows
            for record in row.get("source_records", [])
            for verdict in (record.get("clause_verdicts") or {}).values()
        )
        diagnostics.update({
            "evidence_resolved_count": len(resolved),
            "evidence_resolved_accuracy": _accuracy(resolved),
            "forced_choice_count": sum(
                bool((row.get("decision") or {}).get("forced_choice_used"))
                for row in rows
            ),
            "tie_count": sum(
                len((row.get("decision") or {}).get("tied_answers") or []) > 1
                for row in rows
            ),
            "would_trigger_all_invalid_audit_count": sum(
                bool(
                    (row.get("decision") or {}).get(
                        "would_trigger_all_invalid_audit"
                    )
                )
                for row in rows
            ),
            "schema_downgrade_count": sum(
                int((row.get("decision") or {}).get("schema_downgrades") or 0)
                for row in rows
            ),
            "selected_status_distribution": dict(sorted(selected_statuses.items())),
            "source_bundle_status_distribution": dict(sorted(source_statuses.items())),
            "clause_truth_distribution": dict(sorted(clause_truth.items())),
        })
    if name == "shared_atomic_evidence":
        statuses = Counter(
            str((row.get("decision") or {}).get("status") or "")
            for row in rows
        )
        source_statuses = Counter(
            str(bundle.get("status") or "")
            for row in rows
            for bundle in (row.get("bundles") or {}).values()
        )
        clause_truth = Counter(
            str(verdict.get("truth") or "")
            for row in rows
            for verdict in (row.get("clause_verdicts") or {}).values()
        )
        diagnostics.update({
            "forced_choice_count": sum(
                bool((row.get("decision") or {}).get("forced_choice_used"))
                for row in rows
            ),
            "decision_status_distribution": dict(sorted(statuses.items())),
            "bundle_status_distribution": dict(sorted(source_statuses.items())),
            "clause_truth_distribution": dict(sorted(clause_truth.items())),
        })
    return diagnostics


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _pair_name(first: str, second: str) -> str:
    return f"{first}_to_{second}"


def _transition_cases(
    first: Sequence[Mapping[str, Any]],
    second: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    pairs = _paired_rows(first, second)
    output = []
    for before, after in pairs:
        before_correct = bool(before.get("accuracy"))
        after_correct = bool(after.get("accuracy"))
        output.append({
            "sample_id": before["sample_id"],
            "gold_answer": before.get("gold_answer"),
            "before_answer": before.get("final_answer"),
            "after_answer": after.get("final_answer"),
            "transition": (
                "correct_to_correct"
                if before_correct and after_correct
                else "correct_to_wrong"
                if before_correct
                else "wrong_to_correct"
                if after_correct
                else "wrong_to_wrong"
            ),
        })
    return output


def _plot(run_dir: Path, summaries: Mapping[str, Mapping[str, Any]]) -> None:
    import matplotlib.pyplot as plt

    labels = ["Answer-only", "Private Evidence", "Shared Atomic Evidence"]
    keys = ["answer_only", "private_evidence", "shared_atomic_evidence"]
    accuracy = [100 * float(summaries[key]["accuracy"] or 0) for key in keys]
    regret = [
        100 * float(summaries[key]["selection_regret"] or 0) for key in keys
    ]
    coverage = [100 * float(summaries[key]["coverage"] or 0) for key in keys]
    figure, axis = plt.subplots(figsize=(8.2, 4.8))
    positions = list(range(len(keys)))
    bars = axis.bar(
        positions,
        accuracy,
        width=0.58,
        color=["#7A8793", "#2D7F6E", "#D45D3A"],
        label="Final Accuracy",
    )
    axis.plot(
        positions,
        coverage,
        color="#20262E",
        marker="o",
        linewidth=1.8,
        label="Candidate Coverage",
    )
    for position, value in zip(positions, regret):
        axis.text(
            position,
            max(2, accuracy[position] - 7),
            f"Regret {value:.0f} pp",
            ha="center",
            va="center",
            color="white",
            fontsize=9,
            fontweight="bold",
        )
    axis.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=10)
    axis.set_xticks(positions, labels)
    axis.set_ylabel("Percent of Eval100")
    axis.set_ylim(0, 100)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False, loc="lower right")
    figure.tight_layout()
    figures = run_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures / "evidence_sharing_ablation.png", dpi=220)
    figure.savefig(figures / "evidence_sharing_ablation.pdf")
    plt.close(figure)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Report the CCEA evidence-sharing ablation."
    )
    parser.add_argument("--source-trace", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    source_rows = _read_jsonl(args.source_trace)
    if len(source_rows) != 100:
        parser.error(f"source trace must contain 100 rows, got {len(source_rows)}")
    paths = {
        "answer_only": args.run_dir / "conditions/answer_only.jsonl",
        "private_evidence": args.run_dir / "conditions/private_evidence.jsonl",
        "shared_atomic_evidence": (
            args.run_dir / "conditions/shared_atomic_evidence.jsonl"
        ),
    }
    conditions = {
        name: attach_metrics(_last_by_sample(path), source_rows)
        for name, path in paths.items()
    }
    incomplete = {
        name: len(rows) for name, rows in conditions.items() if len(rows) != 100
    }
    if incomplete:
        parser.error(f"conditions are incomplete: {incomplete}")
    summaries = {}
    for name, rows in conditions.items():
        summary = summarize_condition(rows)
        summary.update(condition_diagnostics(name, rows))
        summaries[name] = summary
    coverage_counts = {
        summary["coverage_count"] for summary in summaries.values()
    }
    if coverage_counts != {80}:
        parser.error(
            "all conditions must preserve the frozen 80/100 Candidate Coverage; "
            f"got {sorted(coverage_counts)}"
        )
    shared_summary = summaries["shared_atomic_evidence"]
    if (
        shared_summary["correct_count"] != 76
        or shared_summary["selection_regret_count"] != 4
    ):
        parser.error(
            "Shared Atomic Evidence must reproduce 76/100 accuracy and 4/100 regret"
        )
    source_by_id = {
        str(row.get("sample_id") or ""): row for row in source_rows
    }
    shared_mismatches = [
        row["sample_id"]
        for row in conditions["shared_atomic_evidence"]
        if row.get("final_answer")
        != (source_by_id[row["sample_id"]].get("decision") or {}).get(
            "final_answer"
        )
    ]
    if shared_mismatches:
        parser.error(
            f"Shared answers differ from the frozen trace: {shared_mismatches}"
        )

    main_rows = []
    conflict_rows = []
    for name, summary in summaries.items():
        main_rows.append({
            "condition": name,
            "coverage_count": summary["coverage_count"],
            "coverage": summary["coverage"],
            "correct_count": summary["correct_count"],
            "accuracy": summary["accuracy"],
            "selection_regret_count": summary["selection_regret_count"],
            "selection_regret": summary["selection_regret"],
            "conditional_selection_accuracy": summary[
                "conditional_selection_accuracy"
            ],
        })
        conflict_rows.append({
            "condition": name,
            "conflict_count": summary["conflict_count"],
            "conflict_correct_count": summary["conflict_correct_count"],
            "conflict_resolution_accuracy": summary[
                "conflict_resolution_accuracy"
            ],
            "covered_conflict_count": summary["covered_conflict_count"],
            "covered_conflict_correct_count": summary[
                "covered_conflict_correct_count"
            ],
            "covered_conflict_resolution_accuracy": summary[
                "covered_conflict_resolution_accuracy"
            ],
        })
    _write_csv(args.run_dir / "main_results.csv", main_rows)
    _write_csv(args.run_dir / "conflict_results.csv", conflict_rows)

    pair_order = [
        ("answer_only", "private_evidence"),
        ("private_evidence", "shared_atomic_evidence"),
        ("answer_only", "shared_atomic_evidence"),
    ]
    pair_rows = []
    case_transitions = {}
    for first_name, second_name in pair_order:
        first = conditions[first_name]
        second = conditions[second_name]
        transition = paired_transition(first, second)
        accuracy_ci = paired_bootstrap_difference(first, second, "accuracy")
        regret_ci = paired_bootstrap_difference(
            first, second, "selection_regret"
        )
        first_conflict = [row for row in first if row["candidate_disagreement"]]
        second_conflict = [row for row in second if row["candidate_disagreement"]]
        conflict_ci = paired_bootstrap_difference(
            first_conflict, second_conflict, "accuracy"
        )
        pair_name = _pair_name(first_name, second_name)
        pair_rows.append({
            "comparison": pair_name,
            **transition,
            "accuracy_difference": accuracy_ci["difference"],
            "accuracy_ci_low": accuracy_ci["ci_low"],
            "accuracy_ci_high": accuracy_ci["ci_high"],
            "regret_difference": regret_ci["difference"],
            "regret_ci_low": regret_ci["ci_low"],
            "regret_ci_high": regret_ci["ci_high"],
            "conflict_accuracy_difference": conflict_ci["difference"],
            "conflict_accuracy_ci_low": conflict_ci["ci_low"],
            "conflict_accuracy_ci_high": conflict_ci["ci_high"],
        })
        case_transitions[pair_name] = _transition_cases(first, second)
    _write_csv(args.run_dir / "paired_transitions.csv", pair_rows)
    (args.run_dir / "case_transitions.json").write_text(
        json.dumps(case_transitions, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    report_payload = {
        "conditions": summaries,
        "paired_comparisons": pair_rows,
    }
    (args.run_dir / "results.json").write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# CCEA Evidence Sharing Ablation",
        "",
        "| Condition | Coverage | Accuracy | Selection Regret | Conditional Selection Accuracy | Conflict Resolution Accuracy | Covered Conflict Resolution Accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    display = {
        "answer_only": "Answer-only",
        "private_evidence": "Private Evidence",
        "shared_atomic_evidence": "Shared Atomic Evidence",
    }
    for name in paths:
        row = summaries[name]
        lines.append(
            f"| {display[name]} | {row['coverage_count']}/100 "
            f"({row['coverage']:.1%}) | {row['correct_count']}/100 "
            f"({row['accuracy']:.1%}) | {row['selection_regret_count']}/100 "
            f"({row['selection_regret']:.1%}) | "
            f"{row['correct_count']}/{row['coverage_count']} "
            f"({row['conditional_selection_accuracy']:.1%}) | "
            f"{row['conflict_correct_count']}/{row['conflict_count']} "
            f"({row['conflict_resolution_accuracy']:.1%}) | "
            f"{row['covered_conflict_correct_count']}/"
            f"{row['covered_conflict_count']} "
            f"({row['covered_conflict_resolution_accuracy']:.1%}) |"
        )
    lines.extend([
        "",
        "Conflict Resolution Accuracy uses all candidate-disagreement samples. "
        "Covered Conflict Resolution Accuracy excludes disagreements where the gold "
        "answer is absent from the frozen candidate set.",
        "",
        "## Paired Comparisons",
        "",
    ])
    for row in pair_rows:
        lines.append(
            f"- `{row['comparison']}`: accuracy difference "
            f"{row['accuracy_difference']:+.1%} "
            f"(95% CI {row['accuracy_ci_low']:+.1%} to "
            f"{row['accuracy_ci_high']:+.1%}), McNemar exact "
            f"p={row['mcnemar_exact_p']:.4f}."
        )
    lines.extend([
        "",
        "All three conditions use the identical frozen candidate set. Gold labels are "
        "joined only in this reporting step and never enter model prompts or selection.",
    ])
    (args.run_dir / "report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    _plot(args.run_dir, summaries)
    print(json.dumps(report_payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
