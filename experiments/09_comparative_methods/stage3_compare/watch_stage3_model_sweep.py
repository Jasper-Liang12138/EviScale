#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from run_stage3_model_sweep import ARMS, MODELS, model_slug
from stage3_common import latest_by_sample, read_jsonl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("runs/stage3_model_sweep_run1"))
    ap.add_argument("--phase", choices=("smoke", "full"), default="full")
    args = ap.parse_args()
    expected = 1 if args.phase == "smoke" else 100
    for model in MODELS:
        for arm in ARMS:
            trace = args.root / args.phase / model_slug(model) / arm / "trace.jsonl"
            if not trace.exists():
                continue
            rows = list(latest_by_sample(read_jsonl(trace)).values())
            ok = [row for row in rows if row.get("status") == "ok"]
            correct = sum(bool(row.get("correct")) for row in ok)
            acc = correct / len(ok) if ok else 0.0
            strict = correct / expected
            calls = sum(float(row.get("logical_calls", 0)) for row in ok) / len(ok) if ok else 0.0
            latency = sum(float(row.get("latency_s", 0)) for row in ok) / len(ok) if ok else 0.0
            cost = sum(float(row.get("usage", {}).get("cost_usd", 0)) for row in rows)
            print(f"{model_slug(model):44s} {arm:9s} {len(ok):3d}/{expected:3d} acc={acc:.2%} strict100={strict:.2%} calls={calls:.2f} latency={latency:.1f}s cost=${cost:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
