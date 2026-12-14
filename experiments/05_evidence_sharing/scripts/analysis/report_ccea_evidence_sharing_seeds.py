#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from report_ccea_evidence_sharing import (
    _last_by_sample,
    _read_jsonl,
    attach_metrics,
    summarize_condition,
)
from run_ccea_evidence_sharing_seeds import DEFAULT_OUTPUT, DEFAULT_SEEDS


DEFAULT_TRACE = Path(
    "/work/home/EviScale/artifacts/staging/"
    "task2_eviscale_core_v6_eval100_704cc11/trace.jsonl"
)
CONDITIONS = (
    "answer_only",
    "private_evidence",
    "shared_atomic_evidence",
)
T_CRITICAL_95 = {5: 2.776}


def aggregate_values(values: Sequence[float]) -> dict[str, float]:
    if not values:
        raise ValueError("aggregate requires at least one value")
    mean = statistics.fmean(values)
    standard_deviation = statistics.stdev(values) if len(values) > 1 else 0.0
    critical = T_CRITICAL_95.get(len(values), 1.96)
    margin = critical * standard_deviation / math.sqrt(len(values))
    return {
        "mean": mean,
        "standard_deviation": standard_deviation,
        "minimum": min(values),
        "maximum": max(values),
        "ci_low": mean - margin,
        "ci_high": mean + margin,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate five seed evidence-sharing repeats."
    )
    parser.add_argument("--source-trace", type=Path, default=DEFAULT_TRACE)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS)
    )
    args = parser.parse_args(argv)

    source_rows = _read_jsonl(args.source_trace)
    seed_results = []
    by_seed: dict[int, dict[str, Mapping[str, Any]]] = {}
    for seed in args.seeds:
        seed_dir = args.run_root / f"seed_{seed}"
        status = json.loads(
            (seed_dir / "run_status.json").read_text(encoding="utf-8")
        )
        if status.get("status") != "COMPLETE":
            parser.error(f"seed {seed} is not complete")
        by_seed[seed] = {}
        for condition in CONDITIONS:
            path = seed_dir / "conditions" / f"{condition}.jsonl"
            rows = attach_metrics(_last_by_sample(path), source_rows)
            summary = summarize_condition(rows)
            if summary["sample_count"] != 100:
                parser.error(f"seed {seed} {condition} is incomplete")
            by_seed[seed][condition] = summary
            seed_results.append({
                "seed": seed,
                "condition": condition,
                **summary,
            })
        coverage_counts = {
            int(by_seed[seed][condition]["coverage_count"])
            for condition in CONDITIONS
        }
        if len(coverage_counts) != 1:
            parser.error(
                f"seed {seed} conditions changed the frozen candidate coverage"
            )

    aggregate = {}
    for condition in CONDITIONS:
        aggregate[condition] = {
            metric: aggregate_values([
                float(by_seed[seed][condition][metric])
                for seed in args.seeds
            ])
            for metric in (
                "accuracy",
                "selection_regret",
                "conditional_selection_accuracy",
                "conflict_resolution_accuracy",
                "covered_conflict_resolution_accuracy",
            )
        }
    comparisons = {}
    for before, after in (
        ("answer_only", "private_evidence"),
        ("private_evidence", "shared_atomic_evidence"),
        ("answer_only", "shared_atomic_evidence"),
    ):
        comparisons[f"{before}_to_{after}"] = aggregate_values([
            float(by_seed[seed][after]["accuracy"])
            - float(by_seed[seed][before]["accuracy"])
            for seed in args.seeds
        ])

    args.run_root.mkdir(parents=True, exist_ok=True)
    with (args.run_root / "seed_results.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        fieldnames = (
            "seed",
            "condition",
            "coverage",
            "accuracy",
            "selection_regret",
            "conditional_selection_accuracy",
            "conflict_count",
            "conflict_resolution_accuracy",
            "covered_conflict_count",
            "covered_conflict_resolution_accuracy",
        )
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in seed_results:
            writer.writerow({key: row.get(key) for key in fieldnames})
    payload = {
        "seeds": list(args.seeds),
        "seed_results": seed_results,
        "aggregate": aggregate,
        "comparisons": comparisons,
        "shared_seed_invariant": len({
            by_seed[seed]["shared_atomic_evidence"]["accuracy"]
            for seed in args.seeds
        }) == 1,
    }
    (args.run_root / "aggregate_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# CCEA Evidence Sharing Five-Seed Repeats",
        "",
        "| Condition | Accuracy mean±sd | Regret mean±sd | Conditional Selection mean±sd | Conflict Resolution mean±sd | Covered Conflict Resolution mean±sd | Accuracy 95% CI |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        accuracy = aggregate[condition]["accuracy"]
        regret = aggregate[condition]["selection_regret"]
        conditional = aggregate[condition]["conditional_selection_accuracy"]
        conflict = aggregate[condition]["conflict_resolution_accuracy"]
        covered_conflict = aggregate[condition][
            "covered_conflict_resolution_accuracy"
        ]
        lines.append(
            f"| {condition} | {accuracy['mean']:.1%}±"
            f"{accuracy['standard_deviation']:.1%} | "
            f"{regret['mean']:.1%}±{regret['standard_deviation']:.1%} | "
            f"{conditional['mean']:.1%}±"
            f"{conditional['standard_deviation']:.1%} | "
            f"{conflict['mean']:.1%}±"
            f"{conflict['standard_deviation']:.1%} | "
            f"{covered_conflict['mean']:.1%}±"
            f"{covered_conflict['standard_deviation']:.1%} | "
            f"[{accuracy['ci_low']:.1%}, {accuracy['ci_high']:.1%}] |"
        )
    lines.extend((
        "",
        "Conflict Resolution uses all candidate-disagreement samples; Covered "
        "Conflict Resolution excludes disagreements where the gold answer is absent "
        "from the frozen candidate set.",
        "",
        "Shared Atomic Evidence is the frozen 76% reference and is therefore "
        "seed-invariant by design.",
        "",
        "## Mean Accuracy Differences",
        "",
    ))
    for name, values in comparisons.items():
        lines.append(
            f"- `{name}`: {values['mean']:+.1%} "
            f"95% CI [{values['ci_low']:+.1%}, {values['ci_high']:+.1%}]"
        )
    (args.run_root / "report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
