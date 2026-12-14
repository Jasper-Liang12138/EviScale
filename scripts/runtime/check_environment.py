#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check a EviScale experiment environment without calling a model API.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("paths"), dict):
        parser.error("config must contain a paths mapping")
    paths = payload["paths"]
    root = Path(__file__).resolve().parents[2]

    def supplied_path(name):
        value = paths.get(name)
        if not isinstance(value, str) or not value.strip():
            return None
        path = Path(value)
        return path if path.is_absolute() else root / path

    def is_file(name):
        path = supplied_path(name)
        return path is not None and path.is_file()

    image_root = supplied_path("image_root")
    checks = {
        "python_3_10_or_newer": sys.version_info >= (3, 10),
        "openrouter_key": bool(os.environ.get("OPENROUTER_API_KEY")),
        "manifest": is_file("manifest"),
        "skill_bank": is_file("skill_bank"),
        "image_root": image_root is not None and image_root.is_dir(),
        "signature_cache": is_file("signature_cache"),
    }
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
