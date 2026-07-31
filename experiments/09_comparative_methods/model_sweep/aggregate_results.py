#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from model_catalog import PENDING_MODELS, REQUESTED_MODELS
from sweep_common import model_slug


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--smoke-root", type=Path)
    ap.add_argument("--methods", default="moa,self_refine")
    args = ap.parse_args()
    output = args.output or args.root
    methods = args.methods.split(",")
    rows = []
    for model in REQUESTED_MODELS:
        for method in methods:
            report = args.root / model_slug(model) / method / "report.json"
            if report.exists():
                rows.append(json.loads(report.read_text(encoding="utf-8")))
            else:
                smoke_trace = (args.smoke_root / model_slug(model) / method / "trace.jsonl") if args.smoke_root else None
                smoke_text = smoke_trace.read_text(encoding="utf-8") if smoke_trace and smoke_trace.exists() else ""
                arm_status = "account_forbidden" if "403: Forbidden" in smoke_text or "HTTP 403" in smoke_text else "missing"
                rows.append({"model": model, "method": method, "expected": 100, "completed": 0, "failures": 100, "status": arm_status})
    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    status = {row["id"]: row["status"] for row in snapshot["models"]}
    for model in PENDING_MODELS:
        rows.append({"model": model, "method": "all", "status": status.get(model, "pending_unavailable")})
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = sorted({key for row in rows for key in row})
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields); writer.writeheader(); writer.writerows(rows)
    md = ["# MoA / Self-Refine Task2 eval100 model sweep", "", "| Model | Method | Completed | Strict ACC | Completed ACC | Calls/q | Latency/q | Cost USD |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        fmt = lambda value: "NA" if value is None else f"{value:.4f}"
        md.append(f"| {row['model']} | {row['method']} | {row.get('completed', 'NA')} | {fmt(row.get('strict_accuracy'))} | {fmt(row.get('completed_accuracy'))} | {fmt(row.get('logical_calls_per_question'))} | {fmt(row.get('mean_latency_s'))} | {fmt(row.get('cost_usd'))} |")
    (output / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
