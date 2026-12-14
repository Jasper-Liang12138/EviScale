from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analysis.exp2_2a_source_heterogeneity import mcnemar_exact


SEEDS = (13, 37, 71, 101, 131)
METHODS = ("direct_repeat", "prompt_diverse", "aha_sources")
METHOD_LABELS = {
    "direct_repeat": "Repeated Direct",
    "prompt_diverse": "Prompt-Diverse",
    "aha_sources": "EviScale Sources",
}
METHOD_SLOTS = {
    "direct_repeat": ("D1", "D2", "D3"),
    "prompt_diverse": ("P1", "P2", "P3"),
    "aha_sources": ("Baseline", "Raw", "Skill"),
}
METRICS = (
    "candidate_coverage",
    "unique_correct_rate",
    "mean_pairwise_error_correlation",
    "disagreement_rate",
    "average_unique_answer_count",
    "answer_diversity",
    "mean_slot_accuracy",
    "ecg_mean",
    "ecg_best",
)
PRIMARY_METRICS = (
    "candidate_coverage",
    "unique_correct_rate",
    "mean_pairwise_error_correlation",
    "ecg_mean",
    "ecg_best",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _answer_id(value: Any) -> str | None:
    if isinstance(value, Mapping):
        value = value.get("answer_id") or value.get("option_id")
    normalized = str(value or "").strip().upper()
    return normalized or None


def _pearson(left: Sequence[int], right: Sequence[int]) -> float | None:
    left_mean = statistics.fmean(left)
    right_mean = statistics.fmean(right)
    left_centered = [value - left_mean for value in left]
    right_centered = [value - right_mean for value in right]
    denominator = math.sqrt(
        sum(value * value for value in left_centered)
        * sum(value * value for value in right_centered)
    )
    if denominator == 0:
        return None
    return sum(
        left_value * right_value
        for left_value, right_value in zip(left_centered, right_centered)
    ) / denominator


def _outcome(answers: Mapping[str, Any], slots: Sequence[str], gold: str) -> dict[str, Any]:
    normalized = [_answer_id(answers.get(slot)) for slot in slots]
    correct = tuple(int(answer == gold) for answer in normalized)
    active = [answer for answer in normalized if answer is not None]
    unique_answers = set(active)
    return {
        "correct": correct,
        "coverage": int(any(correct)),
        "unique_correct": int(sum(correct) == 1),
        "disagreement": int(len(unique_answers) >= 2),
        "unique_answer_count": len(unique_answers),
        "diversity": max(0, len(unique_answers) - 1) / 2,
    }


def load_data(
    artifact_dir: Path,
    source_trace: Path,
) -> tuple[list[str], dict[str, str], dict[str, dict[int, list[dict[str, Any]]]]]:
    source_rows = _read_jsonl(source_trace)
    sample_order = [str(row["sample_id"]) for row in source_rows]
    gold = {
        str(row["sample_id"]): str(
            (row.get("gold_answer") or {}).get("answer_id")
            or (row.get("gold_answer") or {}).get("option_id")
        ).upper()
        for row in source_rows
    }
    if len(sample_order) != 100 or len(set(sample_order)) != 100:
        raise ValueError("source trace must contain exactly 100 unique samples")
    data: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for method in METHODS:
        data[method] = {}
        for run_index, seed in enumerate(SEEDS, start=1):
            path = (
                artifact_dir
                / "methods"
                / method
                / "runs"
                / f"r{run_index}_seed{seed}"
                / "candidates.jsonl"
            )
            rows = _read_jsonl(path)
            by_id = {str(row["sample_id"]): row for row in rows}
            if set(by_id) != set(sample_order):
                missing = sorted(set(sample_order) - set(by_id))
                raise ValueError(
                    f"{method} seed={seed} is incomplete: "
                    f"{len(by_id)}/100, missing={missing[:5]}"
                )
            data[method][seed] = [
                _outcome(
                    by_id[sample_id]["answers"],
                    METHOD_SLOTS[method],
                    gold[sample_id],
                )
                for sample_id in sample_order
            ]
    return sample_order, gold, data


def metrics_for_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    slot_accuracy = [
        statistics.fmean(row["correct"][slot_index] for row in rows)
        for slot_index in range(3)
    ]
    correlations = []
    for left, right in ((0, 1), (0, 2), (1, 2)):
        value = _pearson(
            [1 - row["correct"][left] for row in rows],
            [1 - row["correct"][right] for row in rows],
        )
        if value is not None:
            correlations.append(value)
    coverage = statistics.fmean(row["coverage"] for row in rows)
    mean_slot = statistics.fmean(slot_accuracy)
    best_slot = max(slot_accuracy)
    return {
        "sample_count": total,
        "candidate_coverage": coverage,
        "unique_correct_rate": statistics.fmean(row["unique_correct"] for row in rows),
        "mean_pairwise_error_correlation": (
            statistics.fmean(correlations) if correlations else None
        ),
        "disagreement_rate": statistics.fmean(row["disagreement"] for row in rows),
        "average_unique_answer_count": statistics.fmean(
            row["unique_answer_count"] for row in rows
        ),
        "answer_diversity": statistics.fmean(row["diversity"] for row in rows),
        "slot_accuracy": slot_accuracy,
        "mean_slot_accuracy": mean_slot,
        "best_slot_accuracy": best_slot,
        "ecg_mean": coverage - mean_slot,
        "ecg_best": coverage - best_slot,
    }


def metrics_for_draw(
    method_data: Mapping[int, Sequence[Mapping[str, Any]]],
    seed_draw: Sequence[int],
    question_draw: Sequence[int],
) -> dict[str, float]:
    per_seed = [
        metrics_for_rows([method_data[seed][index] for index in question_draw])
        for seed in seed_draw
    ]
    return {
        metric: statistics.fmean(float(row[metric]) for row in per_seed)
        for metric in METRICS
    }


def percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def holm_adjust(values: Mapping[str, float]) -> dict[str, float]:
    ordered = sorted(values, key=values.get)
    total = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for index, key in enumerate(ordered):
        candidate = min(1.0, (total - index) * values[key])
        running = max(running, candidate)
        adjusted[key] = running
    return adjusted


def bootstrap_analysis(
    data: Mapping[str, Mapping[int, Sequence[Mapping[str, Any]]]],
    *,
    iterations: int,
    random_seed: int,
) -> tuple[dict[str, dict[str, list[float]]], list[dict[str, Any]]]:
    generator = random.Random(random_seed)
    distributions = {
        method: {metric: [] for metric in METRICS}
        for method in METHODS
    }
    differences = {
        control: {metric: [] for metric in METRICS}
        for control in ("direct_repeat", "prompt_diverse")
    }
    for _ in range(iterations):
        seed_draw = [SEEDS[generator.randrange(len(SEEDS))] for _ in SEEDS]
        question_draw = [generator.randrange(100) for _ in range(100)]
        draw_metrics = {
            method: metrics_for_draw(data[method], seed_draw, question_draw)
            for method in METHODS
        }
        for method in METHODS:
            for metric in METRICS:
                distributions[method][metric].append(draw_metrics[method][metric])
        for control in differences:
            for metric in METRICS:
                differences[control][metric].append(
                    draw_metrics["aha_sources"][metric]
                    - draw_metrics[control][metric]
                )

    comparisons = []
    for control in differences:
        actual_eviscale = metrics_for_draw(data["aha_sources"], SEEDS, range(100))
        actual_control = metrics_for_draw(data[control], SEEDS, range(100))
        for metric in METRICS:
            values = differences[control][metric]
            comparisons.append({
                "comparison": f"EviScale Sources vs {METHOD_LABELS[control]}",
                "control": control,
                "metric": metric,
                "eviscale_mean": actual_eviscale[metric],
                "control_mean": actual_control[metric],
                "difference": actual_eviscale[metric] - actual_control[metric],
                "ci95_low": percentile(values, 0.025),
                "ci95_high": percentile(values, 0.975),
            })
    return distributions, comparisons


def paired_permutation_p_values(
    data: Mapping[str, Mapping[int, Sequence[Mapping[str, Any]]]],
    *,
    iterations: int,
    random_seed: int,
) -> dict[str, dict[str, float]]:
    generator = random.Random(random_seed)
    output: dict[str, dict[str, float]] = {}
    for control in ("direct_repeat", "prompt_diverse"):
        actual_eviscale = metrics_for_draw(data["aha_sources"], SEEDS, range(100))
        actual_control = metrics_for_draw(data[control], SEEDS, range(100))
        observed = {
            metric: actual_eviscale[metric] - actual_control[metric]
            for metric in METRICS
        }
        exceedances = {metric: 0 for metric in METRICS}
        for _ in range(iterations):
            swap = [bool(generator.getrandbits(1)) for _ in range(100)]
            permuted_eviscale = {
                seed: [
                    data[control][seed][index]
                    if swap[index] else data["aha_sources"][seed][index]
                    for index in range(100)
                ]
                for seed in SEEDS
            }
            permuted_control = {
                seed: [
                    data["aha_sources"][seed][index]
                    if swap[index] else data[control][seed][index]
                    for index in range(100)
                ]
                for seed in SEEDS
            }
            eviscale_metrics = metrics_for_draw(permuted_eviscale, SEEDS, range(100))
            control_metrics = metrics_for_draw(permuted_control, SEEDS, range(100))
            for metric in METRICS:
                difference = eviscale_metrics[metric] - control_metrics[metric]
                exceedances[metric] += int(
                    abs(difference) >= abs(observed[metric]) - 1e-15
                )
        output[control] = {
            metric: (exceedances[metric] + 1) / (iterations + 1)
            for metric in METRICS
        }
    return output


def attach_paired_significance(
    comparisons: list[dict[str, Any]],
    p_values: Mapping[str, Mapping[str, float]],
) -> None:
    adjusted = {
        metric: holm_adjust({
            control: p_values[control][metric]
            for control in ("direct_repeat", "prompt_diverse")
        })
        for metric in METRICS
    }
    for row in comparisons:
        row["paired_permutation_p"] = p_values[row["control"]][row["metric"]]
        row["holm_p"] = adjusted[row["metric"]][row["control"]]
        row["ci_excludes_zero"] = (
            row["ci95_low"] > 0 or row["ci95_high"] < 0
        )


def per_seed_metrics(
    data: Mapping[str, Mapping[int, Sequence[Mapping[str, Any]]]],
) -> dict[str, dict[int, dict[str, Any]]]:
    return {
        method: {
            seed: metrics_for_rows(data[method][seed])
            for seed in SEEDS
        }
        for method in METHODS
    }


def _mean_sd(values: Sequence[float]) -> tuple[float, float]:
    return statistics.fmean(values), statistics.stdev(values)


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def format_percent(value: float) -> str:
    return f"{100 * value:.2f}%"


def build_report(
    per_seed: Mapping[str, Mapping[int, Mapping[str, Any]]],
    distributions: Mapping[str, Mapping[str, Sequence[float]]],
    comparisons: Sequence[Mapping[str, Any]],
) -> str:
    lines = [
        "# Experiment 2-2A: Effective Candidate Complementarity",
        "",
        "All three methods contain 100/100 samples for each of five paired seeds.",
        "Values in the main table are mean +/- sample SD across seeds.",
        "",
        "| Method | Mean slot accuracy | Coverage | UCR | Error corr. ↓ | Disagreement | Diversity | ECG_mean | ECG_best |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        values = per_seed[method]
        cells = []
        for metric in (
            "mean_slot_accuracy",
            "candidate_coverage",
            "unique_correct_rate",
            "mean_pairwise_error_correlation",
            "disagreement_rate",
            "answer_diversity",
            "ecg_mean",
            "ecg_best",
        ):
            mean, standard_deviation = _mean_sd([
                float(values[seed][metric]) for seed in SEEDS
            ])
            if metric == "mean_pairwise_error_correlation":
                cells.append(f"{mean:.4f} +/- {standard_deviation:.4f}")
            else:
                cells.append(
                    f"{100 * mean:.2f} +/- {100 * standard_deviation:.2f} pp"
                )
        lines.append(f"| {METHOD_LABELS[method]} | " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "## Paired inference",
        "",
        "Two-way paired bootstrap resamples seeds and questions with replacement "
        "for 95% CIs. Paired randomization swaps method labels by question cluster "
        "for p-values (10,000 iterations each, seed=13). Holm correction is applied "
        "across the two EviScale-vs-control comparisons separately for each metric.",
        "",
        "| Metric | Comparison | Difference | 95% CI | Holm p |",
        "|---|---|---:|---:|---:|",
    ])
    for metric in PRIMARY_METRICS:
        for row in comparisons:
            if row["metric"] != metric:
                continue
            scale = 1 if metric == "mean_pairwise_error_correlation" else 100
            suffix = "" if scale == 1 else " pp"
            lines.append(
                f"| {metric} | {row['comparison']} | "
                f"{scale * row['difference']:.4f}{suffix} | "
                f"[{scale * row['ci95_low']:.4f}, "
                f"{scale * row['ci95_high']:.4f}]{suffix} | "
                f"{row['holm_p']:.6f} |"
            )
    lines.extend([
        "",
        "## Interpretation boundary",
        "",
        "EviScale Sources supports effective complementarity only when Coverage/UCR/ECG "
        "improve without a corresponding increase in mean slot accuracy, and paired "
        "uncertainty excludes zero. Diversity alone is not treated as effectiveness.",
    ])
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> dict[str, Any]:
    sample_order, _, data = load_data(args.artifact_dir, args.source_trace)
    per_seed = per_seed_metrics(data)
    distributions, comparisons = bootstrap_analysis(
        data,
        iterations=args.bootstrap_iterations,
        random_seed=args.seed,
    )
    permutation_p = paired_permutation_p_values(
        data,
        iterations=args.permutation_iterations,
        random_seed=args.seed,
    )
    attach_paired_significance(comparisons, permutation_p)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    per_seed_rows = []
    for method in METHODS:
        for seed in SEEDS:
            metrics = per_seed[method][seed]
            row = {
                "method": method,
                "seed": seed,
                **{metric: metrics[metric] for metric in METRICS},
                "best_slot_accuracy": metrics["best_slot_accuracy"],
            }
            for index, slot in enumerate(METHOD_SLOTS[method]):
                row[f"slot_{index + 1}_name"] = slot
                row[f"slot_{index + 1}_accuracy"] = metrics["slot_accuracy"][index]
            per_seed_rows.append(row)
    write_csv(output / "mechanism_metrics_by_seed.csv", per_seed_rows)

    summary_rows = []
    for method in METHODS:
        for metric in METRICS:
            values = [float(per_seed[method][seed][metric]) for seed in SEEDS]
            mean, standard_deviation = _mean_sd(values)
            summary_rows.append({
                "method": method,
                "metric": metric,
                "mean": mean,
                "sd_across_seeds": standard_deviation,
                "hierarchical_ci95_low": percentile(
                    distributions[method][metric], 0.025
                ),
                "hierarchical_ci95_high": percentile(
                    distributions[method][metric], 0.975
                ),
            })
    write_csv(output / "mechanism_summary.csv", summary_rows)
    write_csv(output / "paired_comparisons.csv", comparisons)

    mcnemar_rows = []
    for control in ("direct_repeat", "prompt_diverse"):
        for seed in SEEDS:
            eviscale = [bool(row["coverage"]) for row in data["aha_sources"][seed]]
            other = [bool(row["coverage"]) for row in data[control][seed]]
            result = mcnemar_exact(eviscale, other)
            mcnemar_rows.append({
                "seed": seed,
                "comparison": f"EviScale Sources vs {METHOD_LABELS[control]}",
                **result,
            })
    write_csv(output / "coverage_mcnemar_by_seed.csv", mcnemar_rows)

    report = build_report(per_seed, distributions, comparisons)
    (output / "table_effective_complementarity.md").write_text(
        report, encoding="utf-8"
    )
    payload = {
        "sample_count": len(sample_order),
        "seeds": list(SEEDS),
        "bootstrap_iterations": args.bootstrap_iterations,
        "permutation_iterations": args.permutation_iterations,
        "bootstrap_seed": args.seed,
        "per_seed": per_seed,
        "summary": summary_rows,
        "comparisons": comparisons,
        "mcnemar_by_seed": mcnemar_rows,
    }
    (output / "statistics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    global SEEDS
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--source-trace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    parser.add_argument("--permutation-iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs=5,
        default=list(SEEDS),
        metavar=("S1", "S2", "S3", "S4", "S5"),
        help="Five paired experiment seeds (default: 13 37 71 101 131)",
    )
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != 5:
        parser.error("--seeds requires five distinct values")
    SEEDS = tuple(args.seeds)
    payload = run(args)
    print(json.dumps({
        "sample_count": payload["sample_count"],
        "seeds": payload["seeds"],
        "output_dir": str(args.output_dir),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
