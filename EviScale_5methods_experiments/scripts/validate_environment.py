#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eviscale_repro.common.config import load_release_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the release environment.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--require-api-key", action="store_true")
    args = parser.parse_args()
    for module in ("yaml", "requests", "PIL"):
        importlib.import_module(module)
    config = load_release_config(args.root)
    if args.require_api_key and not os.environ.get("OPENROUTER_API_KEY", "").strip():
        parser.error("OPENROUTER_API_KEY is not set")
    print(
        f"Environment valid: {len(config.models)} models, "
        f"{len(config.methods)} methods, {len(config.seeds)} seeds."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
