#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from model_catalog import REQUESTED_MODELS, build_snapshot, fetch_catalog, save_snapshot


TOKEN_SCENARIOS = {
    "moa": {"expected_prompt": 347300, "expected_completion": 99657, "conservative_prompt": 552100, "conservative_completion": 260000},
    "self_refine": {"expected_prompt": 481300, "expected_completion": 142896, "conservative_prompt": 737300, "conservative_completion": 340000},
}


def cost_estimate(snapshot):
    rows, expected_total, conservative_total = [], 0.0, 0.0
    for model in snapshot["models"]:
        if model["id"] not in REQUESTED_MODELS or model["status"] != "available":
            continue
        prompt_rate = float(model["pricing"].get("prompt") or 0)
        completion_rate = float(model["pricing"].get("completion") or 0)
        for method, tokens in TOKEN_SCENARIOS.items():
            expected = tokens["expected_prompt"] * prompt_rate + tokens["expected_completion"] * completion_rate
            conservative = tokens["conservative_prompt"] * prompt_rate + tokens["conservative_completion"] * completion_rate
            rows.append({"model": model["id"], "method": method, "expected_usd": expected, "conservative_usd": conservative, **tokens})
            expected_total += expected; conservative_total += conservative
    return {"arms": rows, "expected_total_usd": expected_total, "conservative_total_usd": conservative_total, "conservative_plus_10pct_retries_usd": conservative_total * 1.1}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    snapshot = build_snapshot(fetch_catalog())
    save_snapshot(args.output, snapshot)
    estimate = cost_estimate(snapshot)
    args.output.with_name("cost_estimate.json").write_text(json.dumps(estimate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    status = {row["id"]: row for row in snapshot["models"]}
    invalid = [model for model in REQUESTED_MODELS if status[model]["status"] != "available"]
    print(json.dumps(snapshot, ensure_ascii=False, indent=2))
    return 2 if invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())
