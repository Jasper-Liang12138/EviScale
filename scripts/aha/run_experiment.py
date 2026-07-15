#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pcb_aha.config import AHAConfig, TokenBudgets
from pcb_aha.pipeline import RunLimits, RunPaths, run


def _path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], check=False,
        text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    ).stdout.strip()


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run PCB-AHA with Cross-Candidate Evidence Adjudication (CCEA).")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    config_bytes = args.config.read_bytes()
    payload = yaml.safe_load(config_bytes)
    if not isinstance(payload, dict):
        parser.error("experiment config must contain a YAML object")
    if payload.get("aha_version") != "v4.2" or payload.get("ccea_version") != "v4.2":
        parser.error("this release requires aha_version=v4.2 and ccea_version=v4.2")
    run_id = str(payload.get("run_id") or "").strip()
    if not run_id:
        parser.error("config requires run_id")
    artifact_root = _path(str(payload.get("artifact_root") or "/work/home/PCB_AHA/artifacts"))
    run_dir = artifact_root / "staging" / run_id
    if run_dir.exists():
        parser.error(f"staging run already exists: {run_dir}")
    run_dir.mkdir(parents=True)
    paths = payload.get("paths") or {}
    run_config = payload.get("run") or {}
    admission = payload.get("admission") or {}
    manifest = _path(paths["manifest"])
    skill_bank = _path(paths["skill_bank"])
    image_root = _path(paths["image_root"])
    signature_cache = _path(paths["signature_cache"])
    budgets = TokenBudgets(**(payload.get("token_budgets") or {}))
    config = AHAConfig(
        model=str(payload.get("model") or AHAConfig().model),
        skill_retrieval_top_k=int(admission.get("skill_retrieval_top_k", 6)),
        max_admitted_skills=int(admission.get("max_admitted_skills", 3)),
        admit_uncertain=bool(admission.get("admit_uncertain", True)),
        token_budgets=budgets,
    )
    resolved_config = dict(payload)
    resolved_config["artifact_directory"] = str(run_dir)
    (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(resolved_config, sort_keys=False), encoding="utf-8")
    git_commit = _git("rev-parse", "HEAD")
    git_tag = _git("describe", "--tags", "--exact-match")
    git_clean = not bool(_git("status", "--porcelain"))
    provenance = {
        "run_id": run_id,
        "aha_version": "v4.2",
        "ccea_version": "v4.2",
        "git_commit": git_commit,
        "git_tag": git_tag,
        "git_clean": git_clean,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "manifest_sha256": _sha256(manifest),
        "skill_bank_sha256": _sha256(skill_bank),
        "model": config.model,
        "api_provider": "openrouter",
        "command": " ".join(sys.argv),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(run_dir / "provenance.json", provenance)
    _write_json(run_dir / "status.json", {"status": "RUNNING"})
    (run_dir / "run.log").write_text(
        f"RUNNING {provenance['started_at']} {run_id}\n", encoding="utf-8"
    )
    (run_dir / "environment.txt").write_text(
        subprocess.run([sys.executable, "-m", "pip", "freeze"], check=False, text=True, stdout=subprocess.PIPE).stdout,
        encoding="utf-8",
    )
    try:
        report = run(
            RunPaths(
                manifest=manifest,
                out=run_dir / "report.json",
                bank_in=skill_bank,
                bank_out=run_dir / "bank.json",
                trace_out=run_dir / "trace.jsonl",
                image_root=image_root,
                signature_cache=signature_cache,
            ),
            RunLimits(
                train=int(run_config.get("train_limit", 80)),
                eval=int(run_config.get("eval_limit", 20)),
                eval_splits=tuple(run_config.get("eval_splits") or ["val"]),
            ),
            config,
        )
    except Exception as error:
        _write_json(run_dir / "status.json", {"status": "FAILED", "error": str(error)})
        with (run_dir / "run.log").open("a", encoding="utf-8") as stream:
            stream.write(f"FAILED {error}\n")
        raise
    provenance["finished_at"] = datetime.now(timezone.utc).isoformat()
    provenance["sample_count"] = report.get("total", 0)
    _write_json(run_dir / "provenance.json", provenance)
    _write_json(run_dir / "status.json", {"status": "COMPLETE"})
    with (run_dir / "run.log").open("a", encoding="utf-8") as stream:
        stream.write(f"COMPLETE {provenance['finished_at']} samples={provenance['sample_count']}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
