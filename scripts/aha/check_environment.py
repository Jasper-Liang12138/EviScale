#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check a PCB-AHA experiment environment without calling a model API.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = payload.get("paths") if isinstance(payload, dict) else {}
    checks = {
        "python_3_10_or_newer": sys.version_info >= (3, 10),
        "openrouter_key": bool(os.environ.get("OPENROUTER_API_KEY") or os.environ.get("PCB_CAPTIONER_API_KEY")),
        "manifest": Path(paths.get("manifest", "")).is_file(),
        "skill_bank": Path(paths.get("skill_bank", "")).is_file(),
        "image_root": Path(paths.get("image_root", "")).exists(),
        "signature_cache_parent": Path(paths.get("signature_cache", ".")).parent.exists(),
    }
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
