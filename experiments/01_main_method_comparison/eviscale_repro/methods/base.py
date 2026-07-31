from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from eviscale_repro.common.data import Sample


@dataclass(frozen=True)
class MethodResult:
    prediction: str | None
    parse_ok: bool
    calls: tuple[dict[str, Any], ...]
    details: dict[str, Any] = field(default_factory=dict)
    auxiliary_predictions: dict[str, str | None] = field(default_factory=dict)


class ModelClient(Protocol):
    def generate(self, **kwargs: Any): ...


class MethodAdapter(Protocol):
    method_id: str

    def run(
        self,
        sample: Sample,
        client: ModelClient,
        *,
        seed: int,
    ) -> MethodResult: ...


def option_labels(sample: Sample) -> tuple[str, ...]:
    return tuple(chr(ord("A") + index) for index in range(sample.option_count))


def options_text(sample: Sample) -> str:
    return "\n".join(
        f"{label}. {text}" for label, text in zip(option_labels(sample), sample.options)
    )
