#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from stage3_common import latest_by_sample, read_jsonl


def exact_mcnemar(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def summarize_rows(rows: Sequence[Mapping[str, Any]], oracle: Mapping[str, bool]) -> Dict[str, Any]:
    latest = list(latest_by_sample(rows).values())
    completed = [r for r in latest if r.get("status") == "ok" and r.get("prediction")]
    correct = sum(str(r.get("prediction")) == str(r.get("gold")) for r in completed)
    oracle_n = sum(bool(oracle.get(str(r["sample_id"]), False)) for r in completed)
    rescue = sum(bool(oracle.get(str(r["sample_id"]), False)) and r.get("prediction") == r.get("gold") for r in completed)
    harm = sum(bool(oracle.get(str(r["sample_id"]), False)) and r.get("prediction") != r.get("gold") for r in completed)
    latencies = [float(r.get("latency_s", 0.0)) for r in completed]
    logical = [float(r.get("logical_calls", 0)) for r in completed]
    attempts = [float(r.get("api_attempts", r.get("logical_calls", 0))) for r in completed]
    e_rows = [r for r in completed if r.get("prediction") == "E"]
    formal = [r for r in completed if "formal_prediction" in r]
    formal_resolved = [r for r in formal if r.get("formal_prediction")]
    return {
        "total_unique": len(latest),
        "completed": len(completed),
        "failures": len(latest) - len(completed),
        "failure_rate": (len(latest) - len(completed)) / len(latest) if latest else 0.0,
        "correct": correct,
        "accuracy": correct / len(completed) if completed else None,
        "candidate_oracle": oracle_n / len(completed) if completed else None,
        "candidate_oracle_gap": (oracle_n - correct) / len(completed) if completed else None,
        "rescue_count": rescue,
        "harm_count": harm,
        "mean_latency_s": statistics.mean(latencies) if latencies else None,
        "median_latency_s": statistics.median(latencies) if latencies else None,
        "mean_logical_calls": statistics.mean(logical) if logical else None,
        "mean_api_attempts": statistics.mean(attempts) if attempts else None,
        "e_selection_count": len(e_rows),
        "e_accuracy": sum(r.get("gold") == "E" for r in e_rows) / len(e_rows) if e_rows else None,
        "formal_accuracy": sum(r.get("formal_prediction") == r.get("gold") for r in formal) / len(formal) if formal else None,
        "formal_unresolved": len(formal) - len(formal_resolved),
        "forced_choice_rate": sum(bool(r.get("forced_choice")) for r in formal) / len(formal) if formal else None,
    }


def paired_bootstrap(a: Sequence[int], b: Sequence[int], seed: int = 42, draws: int = 10000) -> Tuple[float, float, float]:
    if len(a) != len(b) or not a:
        raise ValueError("paired bootstrap needs equal non-empty vectors")
    rng = random.Random(seed)
    diffs = []
    n = len(a)
    for _ in range(draws):
        ids = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(a[i] - b[i] for i in ids) / n)
    diffs.sort()
    return sum(x - y for x, y in zip(a, b)) / n, diffs[int(.025 * draws)], diffs[min(draws - 1, int(.975 * draws))]


def holm(pvalues: Mapping[str, float]) -> Dict[str, float]:
    ordered = sorted(pvalues.items(), key=lambda kv: kv[1])
    out: Dict[str, float] = {}
    running = 0.0
    m = len(ordered)
    for rank, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (m - rank) * p))
        out[name] = running
    return out


def _load_gold(path: Path) -> Dict[str, str]:
    return {str(r["sample_id"]): str(r["gold_answer"]) for r in read_jsonl(path)}


def _run_rows(root: Path, run: str, arm: str) -> Dict[str, Dict[str, Any]]:
    trace = root / "full" / run / arm / "trace.jsonl"
    return latest_by_sample(read_jsonl(trace)) if trace.exists() else {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--runs", default="run1,run2,run3")
    ap.add_argument("--arms", default="ccea,chateval,reconcile")
    args = ap.parse_args()
    runs, arms = args.runs.split(","), args.arms.split(",")
    gold = _load_gold(args.gold)
    summaries, comparisons = [], {}
    per_run_rows: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
    for run in runs:
        inputs = read_jsonl(args.inputs / f"{run}.jsonl")
        input_digests = {str(r["sample_id"]): r["candidate_digest"] for r in inputs}
        oracle = {str(r["sample_id"]): gold[str(r["sample_id"])] in r["allowed_answers"] for r in inputs}
        per_run_rows[run] = {}
        for arm in arms:
            rows = _run_rows(args.root, run, arm)
            per_run_rows[run][arm] = rows
            item = {"run": run, "arm": arm, **summarize_rows(list(rows.values()), oracle)}
            item["hash_mismatches"] = sum(input_digests.get(sid) != row.get("candidate_digest") for sid, row in rows.items())
            item["candidate_lock_violations"] = sum(
                row.get("prediction") is not None and row.get("prediction") not in next(x["allowed_answers"] for x in inputs if x["sample_id"] == sid)
                for sid, row in rows.items() if sid in input_digests
            )
            summaries.append(item)
        for challenger in ("chateval", "reconcile"):
            if "ccea" not in arms or challenger not in arms:
                continue
            left, right = per_run_rows[run]["ccea"], per_run_rows[run][challenger]
            ids = sorted(set(left) & set(right))
            if len(ids) != 100 or any(
                left[i].get("status") != "ok" or right[i].get("status") != "ok"
                or left[i].get("candidate_digest") != input_digests.get(i)
                or right[i].get("candidate_digest") != input_digests.get(i)
                for i in ids
            ):
                comparisons[f"{run}:ccea_vs_{challenger}"] = {"eligible": False, "paired_n": len(ids)}
                continue
            a = [int(left[i]["prediction"] == gold[i]) for i in ids]
            bvec = [int(right[i]["prediction"] == gold[i]) for i in ids]
            b_only = sum(x == 1 and y == 0 for x, y in zip(a, bvec))
            c_only = sum(x == 0 and y == 1 for x, y in zip(a, bvec))
            diff, lo, hi = paired_bootstrap(a, bvec, seed=42)
            comparisons[f"{run}:ccea_vs_{challenger}"] = {
                "eligible": True, "paired_n": 100, "ccea_only_correct": b_only,
                f"{challenger}_only_correct": c_only, "accuracy_difference": diff,
                "bootstrap_95ci": [lo, hi], "mcnemar_p": exact_mcnemar(b_only, c_only),
            }
        eligible = {k: v["mcnemar_p"] for k, v in comparisons.items() if k.startswith(run + ":") and v.get("eligible")}
        adjusted = holm(eligible)
        for key, p in adjusted.items():
            comparisons[key]["holm_adjusted_p"] = p

    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    with (args.root / "paired_comparisons.json").open("w", encoding="utf-8") as f:
        json.dump(comparisons, f, ensure_ascii=False, indent=2)
    fields = sorted({k for row in summaries for k in row})
    with (args.root / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields); writer.writeheader(); writer.writerows(summaries)
    md = ["# Fixed Candidate Cards Stage-3 comparison", "", "| Run | Arm | N | Accuracy | Oracle gap | Calls/q | Latency/q | Failures |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        fmt = lambda x: "NA" if x is None else f"{x:.4f}"
        md.append(f"| {s['run']} | {s['arm']} | {s['completed']} | {fmt(s['accuracy'])} | {fmt(s['candidate_oracle_gap'])} | {fmt(s['mean_logical_calls'])} | {fmt(s['mean_latency_s'])} | {s['failures']} |")
    md += ["", "## Across-run mean ± sample SD", ""]
    for arm in arms:
        vals = [s["accuracy"] for s in summaries if s["arm"] == arm and s["accuracy"] is not None]
        if vals:
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            md.append(f"- {arm}: {statistics.mean(vals):.4f} ± {sd:.4f}")
    (args.root / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
