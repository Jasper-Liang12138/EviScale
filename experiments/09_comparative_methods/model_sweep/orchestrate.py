#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path
from typing import List

from model_catalog import REQUESTED_MODELS
from sweep_common import model_slug


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("smoke", "full"), required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--smoke-ids", type=Path)
    ap.add_argument("--models", default="available")
    ap.add_argument("--methods", default="moa,self_refine")
    ap.add_argument("--model-workers", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--budget-usd", type=float, default=0.0)
    ap.add_argument("--budget-path", type=Path)
    args = ap.parse_args()
    models = REQUESTED_MODELS if args.models == "available" else args.models.split(",")
    methods = args.methods.split(",")
    script = Path(__file__).with_name("run_arm.py")
    budget_path = args.budget_path or (args.root / "budget.json")

    def run_group(model: str) -> List[int]:
        processes = []
        for method in methods:
            output = args.root / model_slug(model) / method
            output.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, str(script), "--method", method, "--model", model, "--input", str(args.input), "--gold", str(args.gold), "--model-snapshot", str(args.snapshot), "--output", str(output)]
            if args.phase == "smoke":
                command += ["--sample-ids", str(args.smoke_ids)]
            if args.resume:
                command.append("--resume")
            if args.budget_usd > 0:
                command += ["--budget-path", str(budget_path), "--budget-usd", str(args.budget_usd)]
            log = (output / "run.log").open("a", encoding="utf-8")
            processes.append((subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT), log))
        codes = []
        for process, log in processes:
            codes.append(process.wait()); log.close()
        return codes

    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.model_workers) as pool:
        future_map = {pool.submit(run_group, model): model for model in models}
        for future in concurrent.futures.as_completed(future_map):
            model, codes = future_map[future], future.result()
            print(json.dumps({"phase": args.phase, "model": model, "exit_codes": codes}), flush=True)
            if any(code != 0 for code in codes):
                failures.append((model, codes))
    return 2 if failures and args.phase == "smoke" else 0


if __name__ == "__main__":
    raise SystemExit(main())
