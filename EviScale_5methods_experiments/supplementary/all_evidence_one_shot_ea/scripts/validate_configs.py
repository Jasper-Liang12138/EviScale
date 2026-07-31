#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Mapping

import yaml


EXPECTED = (213, 313, 413, 613, 713)
BASE_MODEL = "qwen/qwen3-vl-235b-a22b-thinking"
ROUTED_MODEL = f"{BASE_MODEL}:floor"
SUPPLEMENT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_DIR = SUPPLEMENT_ROOT / "configs" / "seeds"
SECRET_PATTERN = re.compile(r"sk-or-" + r"v1-[A-Za-z0-9_-]{20,}")
PRIVATE_PATHS = ("/work" + "/home/", "/Users" + "/")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{label} must be a mapping")
    return value


def validate(path: Path, expected_seed: int) -> None:
    text = path.read_text(encoding="utf-8")
    _require(SECRET_PATTERN.search(text) is None, f"{path.name}: embedded credential")
    for prefix in PRIVATE_PATHS:
        _require(prefix not in text, f"{path.name}: machine-specific path")

    payload = yaml.safe_load(text)
    root = _mapping(payload, path.name)
    _require(root.get("base_seed") == expected_seed, f"{path.name}: base_seed")
    _require(root.get("model") == BASE_MODEL, f"{path.name}: model")
    _require(root.get("provider") == "novita", f"{path.name}: provider")
    _require(root.get("allow_fallbacks") is False, f"{path.name}: fallback")
    _require(
        root.get("experiment_version") == "all-evidence-one-shot-v1",
        f"{path.name}: experiment_version",
    )
    _require(root.get("task_adapter") == "pcb_bench.task2", f"{path.name}: adapter")

    run = _mapping(root.get("run"), f"{path.name}: run")
    _require(run.get("eval_limit") == 100, f"{path.name}: eval_limit")
    _require(run.get("eval_splits") == ["val", "test"], f"{path.name}: splits")

    sampling = _mapping(root.get("sampling"), f"{path.name}: sampling")
    _require(
        dict(sampling)
        == {"temperature": 0.0, "top_p": 1.0, "seed": expected_seed},
        f"{path.name}: sampling",
    )

    token_budgets = _mapping(
        root.get("token_budgets"), f"{path.name}: token_budgets"
    )
    _require(
        dict(token_budgets) == {"answer": 100, "answer_retry": 300},
        f"{path.name}: token_budgets",
    )
    _require(root.get("input_budget") == 12000, f"{path.name}: input_budget")
    _require(root.get("image_max_edge") == 1536, f"{path.name}: image_max_edge")

    request = _mapping(
        root.get("request_overrides"), f"{path.name}: request_overrides"
    )
    _require(request.get("model") == ROUTED_MODEL, f"{path.name}: request model")
    _require(request.get("temperature") == 0.0, f"{path.name}: request temperature")
    _require(request.get("top_p") == 1.0, f"{path.name}: request top_p")
    _require(request.get("max_tokens") == 100, f"{path.name}: request max_tokens")
    reasoning = _mapping(request.get("reasoning"), f"{path.name}: reasoning")
    _require(
        dict(reasoning) == {"max_tokens": 256, "exclude": True},
        f"{path.name}: reasoning",
    )
    provider = _mapping(request.get("provider"), f"{path.name}: request provider")
    _require(
        dict(provider) == {"only": ["novita"], "allow_fallbacks": False},
        f"{path.name}: request provider",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the five frozen seed configs.")
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    args = parser.parse_args(argv)

    expected_names = {f"seed{seed}.yaml" for seed in EXPECTED}
    actual_names = {path.name for path in args.config_dir.glob("seed*.yaml")}
    _require(actual_names == expected_names, "expected exactly five frozen seed configs")
    for seed in EXPECTED:
        validate(args.config_dir / f"seed{seed}.yaml", seed)
    print("Validated All-Evidence One-Shot with EA configs for 5 seeds.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
