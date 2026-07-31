#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

from stage3_common import candidate_digest, read_jsonl


MODELS = (
    "qwen/qwen3-vl-8b-instruct",
    "qwen/qwen3-vl-235b-a22b-instruct",
    "openai/gpt-5-nano",
    "google/gemini-2.5-flash-lite",
    "meta-llama/llama-4-maverick",
)
ARMS = ("chateval", "reconcile")
PROXY_MODELS = {"openai/gpt-5-nano", "google/gemini-2.5-flash-lite"}


def model_slug(model: str) -> str:
    return model.replace("/", "__")


@dataclasses.dataclass(frozen=True)
class Job:
    model: str
    arm: str
    command: List[str]
    output: Path
    log: Path
    env: Dict[str, str]
    use_proxy: bool


def build_jobs(*, root: Path, output: Path, phase: str, python_bin: str, proxy_url: str) -> List[Job]:
    jobs: List[Job] = []
    for model in MODELS:
        for arm in ARMS:
            arm_output = output / phase / model_slug(model) / arm
            command = [
                python_bin, str(root / "run_stage3_arm.py"),
                "--arm", arm,
                "--input", str(root / "stage3_inputs" / "run1.jsonl"),
                "--gold", str(root / "stage3_inputs" / "gold.jsonl"),
                "--output", str(arm_output),
                "--model", model,
                "--resume",
            ]
            if phase == "smoke":
                command += ["--sample-ids", str(root / "stage3_inputs" / "smoke.txt")]
            elif phase == "full":
                command += ["--seed-trace", str(output / "smoke" / model_slug(model) / arm / "trace.jsonl")]
            else:
                raise ValueError(f"unsupported phase: {phase}")
            env: Dict[str, str] = {}
            use_proxy = model in PROXY_MODELS
            if use_proxy:
                env.update({key: proxy_url for key in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy")})
            if model == "google/gemini-2.5-flash-lite":
                env["OPENROUTER_PROVIDER_ORDER"] = "Google AI Studio"
            jobs.append(Job(model, arm, command, arm_output, arm_output / "run.log", env, use_proxy))
    return jobs


def validate_input(root: Path) -> None:
    rows = read_jsonl(root / "stage3_inputs" / "run1.jsonl")
    if len(rows) != 100 or len({str(row["sample_id"]) for row in rows}) != 100:
        raise ValueError("run1 must contain exactly 100 unique samples")
    for row in rows:
        if row.get("candidate_digest") != candidate_digest(row["candidate_cards"]):
            raise ValueError(f"candidate digest mismatch: {row['sample_id']}")


def run_phase(jobs: List[Job], output: Path, phase: str) -> int:
    processes = []
    proxy_keys = ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy", "OPENROUTER_PROVIDER_ORDER")
    for job in jobs:
        job.output.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        if not job.use_proxy:
            for key in proxy_keys:
                env.pop(key, None)
        env.update(job.env)
        stream = job.log.open("a", encoding="utf-8")
        process = subprocess.Popen(job.command, stdout=stream, stderr=subprocess.STDOUT, env=env)
        processes.append((job, process, stream))
        print(json.dumps({"event": "started", "phase": phase, "model": job.model, "arm": job.arm, "pid": process.pid}), flush=True)
    results = []
    for job, process, stream in processes:
        code = process.wait()
        stream.close()
        results.append({"model": job.model, "arm": job.arm, "exit_code": code})
        print(json.dumps({"event": "finished", "phase": phase, **results[-1]}), flush=True)
    (output / f"{phase}_launch_summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if all(row["exit_code"] == 0 for row in results) else 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("smoke", "full", "all"), default="all")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--python-bin", default=sys.executable)
    ap.add_argument("--proxy-url", default="http://127.0.0.1:17897")
    args = ap.parse_args()
    output = args.output or args.root / "runs" / "stage3_model_sweep_run1"
    output.mkdir(parents=True, exist_ok=True)
    validate_input(args.root)
    phases = ("smoke", "full") if args.phase == "all" else (args.phase,)
    status = 0
    for phase in phases:
        code = run_phase(build_jobs(root=args.root, output=output, phase=phase, python_bin=args.python_bin, proxy_url=args.proxy_url), output, phase)
        status = max(status, code)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
