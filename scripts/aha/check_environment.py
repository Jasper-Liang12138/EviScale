#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def _path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _stanza_resources_ready() -> bool:
    resources = Path(
        os.environ.get("STANZA_RESOURCES_DIR") or Path.home() / "stanza_resources"
    ).expanduser()
    return (resources / "resources.json").is_file() and (resources / "en").is_dir()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check a PCB-AHA experiment environment without calling a model API.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="require the exact cache, Task2 dependencies, and bundle metadata",
    )
    args = parser.parse_args(argv)
    payload = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = payload.get("paths") if isinstance(payload, dict) else {}
    manifest = _path(str(paths.get("manifest") or ""))
    skill_bank = _path(str(paths.get("skill_bank") or ""))
    image_root = _path(str(paths.get("image_root") or ""))
    signature_cache = _path(str(paths.get("signature_cache") or ""))
    checks = {
        "python_3_10_or_newer": sys.version_info >= (3, 10),
        "openrouter_key": bool(os.environ.get("OPENROUTER_API_KEY") or os.environ.get("PCB_CAPTIONER_API_KEY")),
        "manifest": manifest.is_file(),
        "skill_bank": skill_bank.is_file(),
        "image_root": image_root.is_dir(),
        "signature_cache_parent": signature_cache.parent.exists(),
    }
    if args.strict:
        checks.update({
            "signature_cache": signature_cache.is_file(),
            "stanza_installed": importlib.util.find_spec("stanza") is not None,
            "pillow_installed": importlib.util.find_spec("PIL") is not None,
            "stanza_english_resources": _stanza_resources_ready(),
            "repro_bundle_metadata": (image_root.parent / "bundle.json").is_file(),
            "repro_bundle_checksums": (image_root.parent / "SHA256SUMS").is_file(),
        })
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
