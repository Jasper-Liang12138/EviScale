#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from model_catalog import REQUESTED_MODELS
from sweep_common import latest_by_sample, model_slug, read_jsonl


ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, default=Path("runs/task2_eval100_model_sweep/full"))
args = ap.parse_args()
for model in REQUESTED_MODELS:
    for method in ("moa", "self_refine"):
        path = args.root / model_slug(model) / method / "trace.jsonl"
        if not path.exists():
            continue
        rows = list(latest_by_sample(read_jsonl(path)).values())
        completed = [row for row in rows if row.get("status") == "ok"]
        correct = sum(bool(row.get("correct")) for row in completed)
        done_acc = correct / len(completed) if completed else 0.0
        strict_acc = correct / 100
        cost = sum(float(row.get("usage", {}).get("cost_usd", 0)) for row in rows)
        print(f"{model_slug(model):42s} {method:11s} {len(completed):3d}/{100:3d} done_acc={done_acc:.2%} strict100={strict_acc:.2%} trace_cost=${cost:.4f}")
