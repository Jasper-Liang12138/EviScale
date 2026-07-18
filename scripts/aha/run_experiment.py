#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pcb_aha.adapters.registry import create_adapter
from pcb_aha.config import AHAConfig, TokenBudgets
from pcb_aha.contracts import ExperienceRecord
from pcb_aha.pipeline import AHAPipeline
from pcb_aha.runtime import (
    JsonArtifactWriter,
    MemoryExperienceStore,
    SkillBankStore,
    apply_representation_cache,
    load_representation_cache,
)
from pcb_aha.vlm_client import OpenRouterVLM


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
        ["git", "-C", str(ROOT), *args],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ).stdout.strip()


def _write_json(path: Path, payload) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run structured PCB-AHA 5.0.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    config_bytes = args.config.read_bytes()
    payload = yaml.safe_load(config_bytes)
    if not isinstance(payload, dict):
        parser.error("experiment config must contain a YAML object")
    if payload.get("aha_version") != "v5.0" or payload.get("ccea_version") != "v4.2":
        parser.error("this release requires aha_version=v5.0 and ccea_version=v4.2")

    run_id = str(payload.get("run_id") or "").strip()
    if not run_id:
        parser.error("config requires run_id")
    artifact_root = _path(str(payload.get("artifact_root") or "/work/home/PCB_AHA/artifacts"))
    artifact_tier = str(payload.get("artifact_tier") or "staging")
    run_dir = artifact_root / artifact_tier / run_id
    if run_dir.exists():
        parser.error(f"artifact run already exists: {run_dir}")
    run_dir.mkdir(parents=True)

    paths = payload.get("paths") or {}
    run_config = payload.get("run") or {}
    admission = payload.get("admission") or {}
    manifest = _path(paths["manifest"])
    skill_bank = _path(paths["skill_bank"])
    signature_cache = _path(paths["signature_cache"])
    image_root = _path(paths["image_root"])
    adapter = create_adapter(str(payload.get("task_adapter") or ""))
    budgets = TokenBudgets(**(payload.get("token_budgets") or {}))
    aha_config = AHAConfig(
        model=str(payload.get("model") or AHAConfig().model),
        skill_retrieval_top_k=int(admission.get("skill_retrieval_top_k", 6)),
        max_admitted_skills=int(admission.get("max_admitted_skills", 3)),
        admit_uncertain=bool(admission.get("admit_uncertain", True)),
        token_budgets=budgets,
    )

    problems = list(adapter.dataset_codec.load(manifest))
    representation_schema = str(payload.get("representation_schema_version") or "default")
    cache = load_representation_cache(
        signature_cache,
        adapter_id=adapter.identity,
        adapter_version=str(getattr(adapter, "version", "1")),
        schema_version=representation_schema,
    )
    problems = apply_representation_cache(
        problems,
        cache,
        adapter_id=adapter.identity,
        adapter_version=str(getattr(adapter, "version", "1")),
        schema_version=representation_schema,
    )
    train = [problem for problem in problems if problem.split == "train"]
    train_limit = int(run_config.get("train_limit", 0))
    if train_limit:
        train = train[:train_limit]
    eval_splits = set(run_config.get("eval_splits") or ["val"])
    evaluation = [problem for problem in problems if problem.split in eval_splits]
    eval_limit = int(run_config.get("eval_limit", 0))
    if eval_limit:
        evaluation = evaluation[:eval_limit]
    experiences = [
        ExperienceRecord(
            experience_id=problem.sample_id,
            problem=problem.to_inference_input(),
            answer=problem.gold_answer,
        )
        for problem in train
        if problem.gold_answer is not None
    ]

    resolved_config = dict(payload)
    resolved_config["artifact_directory"] = str(run_dir)
    (run_dir / "config.resolved.yaml").write_text(
        yaml.safe_dump(resolved_config, sort_keys=False), encoding="utf-8"
    )
    skill_bank_payload = json.loads(skill_bank.read_text(encoding="utf-8"))
    configured_builder = str(payload.get("skill_builder") or "")
    if configured_builder and skill_bank_payload.get("builder_id") != configured_builder:
        parser.error(
            "configured skill_builder does not match the Skill Bank artifact"
        )
    provenance = {
        "run_id": run_id,
        "aha_version": "v5.0",
        "ccea_version": "v4.2",
        "adapter_id": adapter.identity,
        "adapter_version": str(getattr(adapter, "version", "1")),
        "representation_schema_version": representation_schema,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_clean": not bool(_git("status", "--porcelain")),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "manifest_sha256": _sha256(manifest),
        "skill_bank_sha256": _sha256(skill_bank),
        "skill_builder_id": str(skill_bank_payload.get("builder_id") or ""),
        "skill_builder_version": str(skill_bank_payload.get("builder_version") or ""),
        "model": aha_config.model,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(run_dir / "provenance.json", provenance)
    _write_json(run_dir / "status.json", {"status": "RUNNING"})

    client = OpenRouterVLM(model=aha_config.model, image_root=image_root)
    pipeline = AHAPipeline(
        adapter=adapter,
        client=client,
        experience_store=MemoryExperienceStore(experiences),
        skill_store=SkillBankStore(skill_bank),
        artifact_writer=JsonArtifactWriter(run_dir),
        config=aha_config,
    )
    try:
        report = pipeline.run(evaluation)
    except Exception as error:
        _write_json(run_dir / "status.json", {"status": "FAILED", "error": str(error)})
        raise
    provenance["finished_at"] = datetime.now(timezone.utc).isoformat()
    provenance["sample_count"] = report["completed"]
    _write_json(run_dir / "provenance.json", provenance)
    _write_json(run_dir / "status.json", {"status": "COMPLETE"})
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
