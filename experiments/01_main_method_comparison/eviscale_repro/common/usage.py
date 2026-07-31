from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0

    @classmethod
    def from_mapping(cls, value: dict[str, Any] | None) -> "Usage":
        value = value or {}
        return cls(
            prompt_tokens=int(value.get("prompt_tokens") or 0),
            completion_tokens=int(value.get("completion_tokens") or 0),
            total_tokens=int(value.get("total_tokens") or 0),
            cost=float(value.get("cost") or 0.0),
        )

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def sum_usage(values: Iterable[Usage]) -> Usage:
    rows = tuple(values)
    return Usage(
        prompt_tokens=sum(row.prompt_tokens for row in rows),
        completion_tokens=sum(row.completion_tokens for row in rows),
        total_tokens=sum(row.total_tokens for row in rows),
        cost=sum(row.cost for row in rows),
    )
