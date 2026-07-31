#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from analyze_stage3_compare import summarize_rows
from run_stage3_model_sweep import ARMS, MODELS, model_slug
from stage3_common import latest_by_sample, read_jsonl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--gold", type=Path, required=True)
    args = ap.parse_args()
    inputs = read_jsonl(args.inputs / "run1.jsonl")
    allowed = {str(row["sample_id"]): set(row["allowed_answers"]) for row in inputs}
    digests = {str(row["sample_id"]): row["candidate_digest"] for row in inputs}
    gold = {str(row["sample_id"]): str(row["gold_answer"]) for row in read_jsonl(args.gold)}
    oracle = {sid: gold[sid] in answers for sid, answers in allowed.items()}
    summaries = []
    for model in MODELS:
        for arm in ARMS:
            trace = args.root / "full" / model_slug(model) / arm / "trace.jsonl"
            rows = latest_by_sample(read_jsonl(trace)) if trace.exists() else {}
            item = {"model": model, "arm": arm, **summarize_rows(list(rows.values()), oracle)}
            item["hash_mismatches"] = sum(row.get("candidate_digest") != digests.get(sid) for sid, row in rows.items())
            item["candidate_lock_violations"] = sum(row.get("prediction") is not None and row.get("prediction") not in allowed.get(sid, set()) for sid, row in rows.items())
            item["cost_usd"] = sum(float(row.get("usage", {}).get("cost_usd", 0)) for row in rows.values())
            summaries.append(item)
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = sorted({key for row in summaries for key in row})
    with (args.root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields); writer.writeheader(); writer.writerows(summaries)
    lines = ["# Stage-3 five-model sweep", "", "| Model | Arm | N | Accuracy | Calls/q | Latency/q | Cost | Failures |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in summaries:
        fmt = lambda value: "NA" if value is None else f"{value:.4f}"
        lines.append(f"| {row['model']} | {row['arm']} | {row['completed']} | {fmt(row['accuracy'])} | {fmt(row['mean_logical_calls'])} | {fmt(row['mean_latency_s'])} | ${row['cost_usd']:.4f} | {row['failures']} |")
    (args.root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
