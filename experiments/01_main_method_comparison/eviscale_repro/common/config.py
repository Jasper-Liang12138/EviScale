from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


MODEL_ORDER = (
    "qwen/qwen3-vl-30b-a3b-instruct",
    "qwen/qwen3-vl-8b-instruct",
    "openai/gpt-5-nano",
    "google/gemini-2.5-flash-lite",
)
METHOD_ORDER = (
    "direct",
    "graph_of_thoughts",
    "self_refine",
    "self_consistency",
    "ranked_voting_sc",
    "debate_or_vote",
    "multi_agent_debate",
    "eviscale",
)
SEED_ORDER = (213, 313, 413, 613, 713)


def _slug(value: str) -> str:
    leaf = value.rsplit("/", 1)[-1]
    return re.sub(r"[^a-z0-9.]+", "-", leaf.lower()).strip("-")


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return dict(value)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    provider_model_id: str
    provider: str
    request: dict[str, Any]


@dataclass(frozen=True)
class MethodSpec:
    method_id: str
    display_name: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class JobSpec:
    method_id: str
    model_key: str
    model_id: str
    seed: int
    job_id: str
    eval_limit: int


@dataclass(frozen=True)
class ReleaseConfig:
    root: Path
    schema_version: int
    models: tuple[ModelSpec, ...]
    methods: tuple[MethodSpec, ...]
    seeds: tuple[int, ...]
    eval_limit: int
    dataset_digest: str

    @property
    def model_ids(self) -> tuple[str, ...]:
        return tuple(model.provider_model_id for model in self.models)

    @property
    def method_ids(self) -> tuple[str, ...]:
        return tuple(method.method_id for method in self.methods)

    def model(self, key_or_id: str) -> ModelSpec:
        for model in self.models:
            if key_or_id in {model.key, model.provider_model_id}:
                return model
        raise KeyError(f"unknown model: {key_or_id}")

    def method(self, method_id: str) -> MethodSpec:
        for method in self.methods:
            if method.method_id == method_id:
                return method
        raise KeyError(f"unknown method: {method_id}")


def load_release_config(root: Path) -> ReleaseConfig:
    root = root.resolve()
    models_doc = _mapping(
        yaml.safe_load((root / "configs" / "models.yaml").read_text(encoding="utf-8")),
        "models config",
    )
    experiments_doc = _mapping(
        yaml.safe_load(
            (root / "configs" / "experiments.yaml").read_text(encoding="utf-8")
        ),
        "experiments config",
    )
    raw_models = models_doc.get("models")
    raw_methods = experiments_doc.get("methods")
    raw_seeds = experiments_doc.get("seeds")
    if not isinstance(raw_models, list) or not isinstance(raw_methods, list):
        raise ValueError("models and methods must be lists")
    if not isinstance(raw_seeds, list):
        raise ValueError("seeds must be a list")

    models = tuple(
        ModelSpec(
            key=str(row["key"]),
            display_name=str(row["display_name"]),
            provider_model_id=str(row["provider_model_id"]),
            provider=str(row.get("provider", "openrouter")),
            request=_mapping(row.get("request", {}), "model request"),
        )
        for row in raw_models
        if isinstance(row, dict)
    )
    methods = tuple(
        MethodSpec(
            method_id=str(row["id"]),
            display_name=str(row["display_name"]),
            parameters=_mapping(row.get("parameters", {}), "method parameters"),
        )
        for row in raw_methods
        if isinstance(row, dict)
    )
    seeds = tuple(int(seed) for seed in raw_seeds)
    schema_version = int(experiments_doc.get("schema_version", 0))
    eval_limit = int(experiments_doc.get("eval_limit", 0))
    dataset_digest = str(experiments_doc.get("locked_sample_ids_sha256", ""))

    if tuple(model.provider_model_id for model in models) != MODEL_ORDER:
        raise ValueError("models.yaml does not match the frozen model order")
    if tuple(method.method_id for method in methods) != METHOD_ORDER:
        raise ValueError("experiments.yaml does not match the frozen method order")
    if seeds != SEED_ORDER:
        raise ValueError("experiments.yaml does not match the frozen seed order")
    if schema_version != 1 or eval_limit != 100:
        raise ValueError("release requires schema version 1 and eval_limit 100")
    if len(models) != len(raw_models) or len(methods) != len(raw_methods):
        raise ValueError("model and method entries must be mappings")
    return ReleaseConfig(
        root=root,
        schema_version=schema_version,
        models=models,
        methods=methods,
        seeds=seeds,
        eval_limit=eval_limit,
        dataset_digest=dataset_digest,
    )


def expand_matrix(config: ReleaseConfig) -> tuple[JobSpec, ...]:
    jobs = tuple(
        JobSpec(
            method_id=method.method_id,
            model_key=model.key,
            model_id=model.provider_model_id,
            seed=seed,
            job_id=f"{method.method_id}--{_slug(model.provider_model_id)}--seed{seed}",
            eval_limit=config.eval_limit,
        )
        for method in config.methods
        for model in config.models
        for seed in config.seeds
    )
    identities = {(job.method_id, job.model_id, job.seed) for job in jobs}
    if len(jobs) != 160 or len(identities) != 160:
        raise ValueError("standard release matrix must contain 160 unique jobs")
    return jobs
