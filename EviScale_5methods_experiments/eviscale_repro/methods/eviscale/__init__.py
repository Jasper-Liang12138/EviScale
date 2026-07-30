from __future__ import annotations

from collections.abc import Callable
from typing import Any

from eviscale_repro.methods.base import MethodResult


class EviScale:
    """Bridge to the frozen EviScale core shipped in the repository."""

    method_id = "eviscale"

    def __init__(self, backend: Callable[..., MethodResult] | None = None) -> None:
        self.backend = backend

    def run(self, sample, client, *, seed: int) -> MethodResult:
        if self.backend is None:
            raise RuntimeError(
                "EviScale requires the repository core backend and its Skill Bank; "
                "use the release runner, not the sample-level adapter directly"
            )
        result = self.backend(sample, client, seed)
        if not isinstance(result, MethodResult):
            raise TypeError("EviScale backend must return MethodResult")
        return result
