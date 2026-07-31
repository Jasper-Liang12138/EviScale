from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from scripts.repro.bundle import (
    BUNDLE_DIRECTORY,
    build_bundle,
    install_archive,
    row_asset_uris,
    select_run_rows,
    sha256_file,
    verify_bundle,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    repository = tmp_path / "repository"
    data = tmp_path / "data"
    images = data / "images"
    for name in ("train.png", "eval.png", "unused.png"):
        images.mkdir(parents=True, exist_ok=True)
        (images / name).write_bytes(name.encode("ascii"))
    rows = [
        {
            "sample_id": "train-1",
            "split": "train",
            "question": "train",
            "options": [["A", "a"], ["B", "b"]],
            "answer": "A",
            "image_path": "train.png",
        },
        {
            "sample_id": "eval-1",
            "split": "val",
            "question": "eval",
            "options": [["A", "a"], ["B", "b"]],
            "answer": "B",
            "image_path": "eval.png",
        },
        {
            "sample_id": "unused-1",
            "split": "test",
            "question": "unused",
            "options": [["A", "a"], ["B", "b"]],
            "answer": "A",
            "image_path": "unused.png",
        },
    ]
    manifest = data / "manifest.jsonl"
    _write_jsonl(manifest, rows)
    skill_bank = data / "skill_bank.json"
    skill_bank.write_text(
        json.dumps(
            {
                "schema_version": "test",
                "builder_id": "task2.simple_kimi_v1",
                "builder_version": "test",
                "task": "task2",
                "source_manifest_hash": "test",
                "build_config": {},
                "skills": [],
                "validation_summary": {},
                "provenance": {},
            }
        ),
        encoding="utf-8",
    )
    cache = data / "cache.jsonl"
    _write_jsonl(
        cache,
        [
            {"sample_id": "train-1", "representation": {"shape": "x"}},
            {"sample_id": "eval-1", "representation": {"shape": "y"}},
        ],
    )
    config = {
        "model": "test/model",
        "paths": {
            "manifest": str(manifest),
            "skill_bank": str(skill_bank),
            "signature_cache": str(cache),
            "image_root": str(images),
        },
        "run": {
            "train_limit": 1,
            "eval_limit": 1,
            "eval_splits": ["val"],
        },
        "sampling": {"baseline_shg": {"temperature": 0.8}},
    }
    config_path = repository / "config.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    license_path = data / "LICENSE"
    license_path.write_text("redistribution permitted\n", encoding="utf-8")
    return repository, config_path, license_path


def test_bundle_contains_only_selected_media_and_preserves_inputs(tmp_path: Path):
    repository, config_path, license_path = _fixture(tmp_path)
    archive = tmp_path / "bundle.tar.gz"
    result = build_bundle(
        repo_root=repository,
        config_path=config_path,
        output=archive,
        dataset_license=license_path,
        acknowledge_data_rights=True,
    )
    destination = tmp_path / "installed"
    metadata = install_archive(
        archive_path=archive,
        destination=destination,
        expected_sha256=result["archive_sha256"],
    )
    bundle_root = destination / BUNDLE_DIRECTORY
    assert metadata["selection"]["sample_count"] == 2
    assert metadata["selection"]["asset_count"] == 2
    assert (bundle_root / "images/train.png").is_file()
    assert (bundle_root / "images/eval.png").is_file()
    assert not (bundle_root / "images/unused.png").exists()
    assert verify_bundle(bundle_root)["model"] == "test/model"
    checksum = archive.with_suffix(archive.suffix + ".sha256")
    assert sha256_file(archive) in checksum.read_text(encoding="utf-8")


def test_bundle_requires_explicit_data_rights_acknowledgement(tmp_path: Path):
    repository, config_path, license_path = _fixture(tmp_path)
    with pytest.raises(ValueError, match="acknowledge-data-rights"):
        build_bundle(
            repo_root=repository,
            config_path=config_path,
            output=tmp_path / "bundle.tar.gz",
            dataset_license=license_path,
            acknowledge_data_rights=False,
        )


def test_bundle_rejects_path_traversal_media(tmp_path: Path):
    repository, config_path, license_path = _fixture(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    manifest = Path(config["paths"]["manifest"])
    rows = [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows[0]["image_path"] = "../secret.png"
    _write_jsonl(manifest, rows)
    with pytest.raises(ValueError, match="safe relative path"):
        build_bundle(
            repo_root=repository,
            config_path=config_path,
            output=tmp_path / "bundle.tar.gz",
            dataset_license=license_path,
            acknowledge_data_rights=True,
        )


def test_manifest_selection_and_option_media_are_accounted_for():
    rows = [
        {"sample_id": "t1", "split": "train"},
        {"sample_id": "v1", "split": "val"},
        {"sample_id": "x1", "split": "test"},
    ]
    train, evaluation = select_run_rows(
        rows,
        {"train_limit": 1, "eval_limit": 1, "eval_splits": ["val", "test"]},
    )
    assert [row["sample_id"] for row in train] == ["t1"]
    assert [row["sample_id"] for row in evaluation] == ["v1"]
    assert row_asset_uris(
        {
            "media_assets": [{"uri": "question.png"}],
            "options": [
                {"option_id": "A", "media_assets": [{"uri": "answer.png"}]}
            ],
        }
    ) == ("question.png", "answer.png")
