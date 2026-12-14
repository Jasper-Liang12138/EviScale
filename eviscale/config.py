from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class SamplingParameters:
    temperature: float
    top_p: float
    seed: int

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")

    def to_kwargs(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class SamplingConfig:
    ea_gate: SamplingParameters = field(
        default_factory=lambda: SamplingParameters(0.0, 1.0, 13)
    )
    evidence_fusion: SamplingParameters = field(
        default_factory=lambda: SamplingParameters(0.0, 1.0, 13)
    )
    clause_verifier: SamplingParameters = field(
        default_factory=lambda: SamplingParameters(0.0, 1.0, 13)
    )
    baseline_shg: SamplingParameters = field(
        default_factory=lambda: SamplingParameters(0.8, 0.95, 13)
    )
    raw_shg: SamplingParameters = field(
        default_factory=lambda: SamplingParameters(0.8, 0.95, 37)
    )
    skill_shg: SamplingParameters = field(
        default_factory=lambda: SamplingParameters(0.8, 0.95, 71)
    )
    contrastive: SamplingParameters = field(
        default_factory=lambda: SamplingParameters(0.1, 1.0, 13)
    )
    strict: SamplingParameters = field(
        default_factory=lambda: SamplingParameters(0.1, 1.0, 13)
    )

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None) -> "SamplingConfig":
        values: dict[str, SamplingParameters] = {}
        for role in cls.__dataclass_fields__:
            row = (payload or {}).get(role)
            if row is None:
                continue
            if not isinstance(row, Mapping):
                raise ValueError(f"sampling.{role} must be an object")
            defaults = getattr(cls(), role)
            values[role] = SamplingParameters(
                temperature=float(row.get("temperature", defaults.temperature)),
                top_p=float(row.get("top_p", defaults.top_p)),
                seed=int(row.get("seed", defaults.seed)),
            )
        return cls(**values)

    def for_role(self, role: str) -> SamplingParameters:
        if role not in self.__dataclass_fields__:
            raise ValueError(f"unknown VLM sampling role: {role}")
        return getattr(self, role)

    def to_dict(self) -> dict[str, dict[str, float | int]]:
        return {
            role: asdict(getattr(self, role))
            for role in self.__dataclass_fields__
        }


@dataclass(frozen=True)
class TokenBudgets:
    baseline_shg: int = 1000
    raw_shg: int = 1400
    skill_shg: int = 1600
    gate_retry: int = 4096
    baseline_shg_retry: int = 2400
    raw_shg_retry: int = 3200
    skill_shg_retry: int = 4096
    evidence_fusion_retry: int = 2400
    clause_verifier_retry: int = 4096
    contrastive: int = 500
    contrastive_retry: int = 1800
    strict: int = 300
    strict_retry: int = 1200
    candidate: int = 1200
    gate: int = 800
    evidence_fusion: int = 800
    clause_verifier: int = 1000

    def shg(self, source: str) -> int:
        return int(getattr(self, f"{source}_shg"))

    def shg_retry(self, source: str) -> int:
        return int(getattr(self, f"{source}_shg_retry"))


@dataclass(frozen=True)
class InputBudgets:
    ea_gate: int = 4000
    baseline_shg: int = 3000
    raw_shg: int = 8000
    skill_shg: int = 8000
    evidence_fusion: int = 4000
    clause_verifier: int = 8000
    contrastive: int = 5000
    strict: int = 4000

    def shg(self, source: str) -> int:
        return int(getattr(self, f"{source}_shg"))


@dataclass(frozen=True)
class ConcurrencyConfig:
    ea_workers: int = 4
    shg_workers: int = 3
    max_inflight_vlm_calls: int = 4
    sample_workers: int = 1

    def __post_init__(self) -> None:
        if min(
            self.ea_workers,
            self.shg_workers,
            self.max_inflight_vlm_calls,
            self.sample_workers,
        ) < 1:
            raise ValueError("concurrency values must be positive")
        if self.sample_workers != 1:
            raise ValueError("sample-level parallelism is disabled")


@dataclass(frozen=True)
class EviScaleConfig:
    model: str = "qwen/qwen3-vl-30b-a3b-instruct"
    skill_retrieval_top_k: int = 6
    max_admitted_skills: int = 3
    admit_uncertain: bool = True
    max_audit_rounds: int = 2
    blind_ccea_ids: bool = True
    token_budgets: TokenBudgets = field(default_factory=TokenBudgets)
    input_budgets: InputBudgets = field(default_factory=InputBudgets)
    concurrency: ConcurrencyConfig = field(default_factory=ConcurrencyConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)

    def __post_init__(self) -> None:
        if self.max_audit_rounds not in {1, 2}:
            raise ValueError("max_audit_rounds must be 1 or 2")

# Compatibility with previously distributed clients.
AHAConfig = EviScaleConfig
