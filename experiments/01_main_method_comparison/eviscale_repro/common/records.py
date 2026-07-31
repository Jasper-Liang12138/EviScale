from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


TERMINAL_STATES = {"valid", "skipped", "parse_failure"}


@dataclass(frozen=True)
class TerminalRecord:
    sample_id: str
    state: str
    prediction: str | None
    gold: str
    correct: bool
    method_id: str
    model_id: str
    seed: int
    raw_response: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.state not in TERMINAL_STATES:
            raise ValueError(f"invalid terminal state: {self.state}")
        if self.state == "valid" and self.prediction is None:
            raise ValueError("valid records require a prediction")
        if self.correct != (self.state == "valid" and self.prediction == self.gold):
            raise ValueError("correct flag does not match prediction and gold")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
