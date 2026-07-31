#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.task2_multi_hypothesis_shg.frozen_replay import (
    FrozenReplayPaths,
    run_frozen_shg_ccea,
)
from eviscale.config import AHAConfig, TokenBudgets


def _path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Multi-Hypothesis SHG with EA frozen from a source trace."
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        parser.error("config must contain a YAML object")
    run_id = str(payload.get("run_id") or "").strip()
    if not run_id:
        parser.error("config requires run_id")
    if payload.get("hypothesis_generation", {}).get("max_hypotheses_per_source") != 2:
        parser.error("pilot config must set max_hypotheses_per_source: 2")

    artifact_root = _path(str(payload.get("artifact_root") or "/work/home/PCB_AHA/artifacts"))
    tier = str(payload.get("artifact_tier") or "development")
    run_dir = artifact_root / tier / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    paths = payload.get("paths") or {}
    run = payload.get("run") or {}
    admission = payload.get("admission") or {}
    budgets = TokenBudgets(**(payload.get("token_budgets") or {}))
    config = AHAConfig(
        model=str(payload.get("model") or AHAConfig().model),
        skill_retrieval_top_k=int(admission.get("skill_retrieval_top_k", 6)),
        max_admitted_skills=int(admission.get("max_admitted_skills", 3)),
        admit_uncertain=bool(admission.get("admit_uncertain", True)),
        max_hypotheses_per_source=2,
        token_budgets=budgets,
    )
    (run_dir / "config.resolved.yaml").write_text(
        yaml.safe_dump(payload, sort_keys=False), encoding="utf-8",
    )
    replay_paths = FrozenReplayPaths(
        manifest=_path(str(paths["manifest"])),
        source_trace=_path(str(paths["source_trace"])),
        skill_bank=_path(str(paths["skill_bank"])),
        signature_cache=_path(str(paths["signature_cache"])),
        image_root=_path(str(paths["image_root"])),
        report_out=run_dir / "report.json",
        trace_out=run_dir / "trace.jsonl",
        pilot_manifest=(
            _path(str(paths["pilot_manifest"]))
            if paths.get("pilot_manifest") else None
        ),
        failures_out=run_dir / "e_only_failures.jsonl",
    )
    report = run_frozen_shg_ccea(
        replay_paths,
        config=config,
        train_limit=int(run.get("train_limit", 170)),
        eval_limit=int(run.get("eval_limit", 20)),
        expected_source_count=int(run.get("expected_source_count", 100)),
    )
    (run_dir / "status.json").write_text(
        json.dumps({"status": "COMPLETE", "sample_count": report["total"]}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
