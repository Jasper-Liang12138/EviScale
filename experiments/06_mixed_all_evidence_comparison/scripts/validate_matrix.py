#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, NamedTuple

import yaml


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MATRIX = EXPERIMENT_ROOT / "configs" / "matrix.yaml"
EXPECTED_MODELS = (
    ("qwen3_vl_30b_a3b", "qwen/qwen3-vl-30b-a3b-instruct"),
    ("qwen3_vl_8b", "qwen/qwen3-vl-8b-instruct"),
    ("gpt_5_nano", "openai/gpt-5-nano"),
    ("gemini_2_5_flash_lite", "google/gemini-2.5-flash-lite"),
)
EXPECTED_SEEDS = (213, 313, 413, 613, 713)


class MatrixJob(NamedTuple):
    model_key: str
    model: str
    provider: str
    seed: int


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_matrix(payload: Mapping[str, Any]) -> list[MatrixJob]:
    _require(payload.get("schema_version") == 1, "matrix schema_version must be 1")
    _require(payload.get("method") == "mixed_all_evidence", "unexpected method")
    models = payload.get("models")
    _require(isinstance(models, list), "matrix models must be a list")
    actual_models: list[tuple[str, str]] = []
    providers: dict[str, str] = {}
    for row in models:
        _require(isinstance(row, Mapping), "matrix model entries must be mappings")
        model_key = str(row.get("key") or "")
        model = str(row.get("model") or "")
        provider = str(row.get("provider") or "")
        _require("thinking" not in model.lower(), "Thinking models are not part of this matrix")
        _require(provider == "openrouter", f"unsupported provider for {model_key}")
        actual_models.append((model_key, model))
        providers[model_key] = provider
    _require(tuple(actual_models) == EXPECTED_MODELS, "matrix must contain the frozen four models")

    seeds = payload.get("seeds")
    _require(isinstance(seeds, list), "matrix seeds must be a list")
    _require(tuple(seeds) == EXPECTED_SEEDS, "matrix must contain the frozen five seeds")
    expected_jobs = len(EXPECTED_MODELS) * len(EXPECTED_SEEDS)
    _require(payload.get("expected_jobs") == expected_jobs, "expected_jobs must be 20")

    return [
        MatrixJob(model_key, model, providers[model_key], seed)
        for model_key, model in EXPECTED_MODELS
        for seed in EXPECTED_SEEDS
    ]


def load_and_validate(path: Path) -> list[MatrixJob]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    _require(isinstance(payload, Mapping), "matrix must be a YAML mapping")
    return validate_matrix(payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the frozen four-model matrix.")
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    args = parser.parse_args(argv)
    jobs = load_and_validate(args.matrix)
    print(f"Validated {len(jobs)} jobs: 4 models x 5 seeds.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
