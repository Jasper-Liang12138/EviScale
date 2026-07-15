from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TokenBudgets:
    candidate: int = 1200
    gate: int = 1000
    observation_normalization: int = 1600
    observation_verification: int = 1600
    alignment: int = 4096
    contrastive: int = 1200


@dataclass(frozen=True)
class AHAConfig:
    model: str = "qwen/qwen3-vl-30b-a3b-instruct"
    skill_retrieval_top_k: int = 6
    max_admitted_skills: int = 3
    admit_uncertain: bool = True
    token_budgets: TokenBudgets = field(default_factory=TokenBudgets)
