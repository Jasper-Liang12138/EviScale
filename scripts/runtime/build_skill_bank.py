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

from skill_builders.base import BuildContext
from skill_builders.registry import get_builder
import skill_builders.task2.simple_kimi_v1  # noqa: F401


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build a EviScale Skill Bank through a registered task plugin.")
    parser.add_argument("--builder", required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        parser.error("builder config must contain a YAML object")
    artifact = get_builder(args.builder).build(BuildContext(args.config, payload))
    print(json.dumps(artifact.validation_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
