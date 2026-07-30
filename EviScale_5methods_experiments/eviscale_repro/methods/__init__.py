from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .debate_or_vote import DebateOrVote
from .eviscale import EviScale
from .graph_of_thoughts import GraphOfThoughts
from .ranked_voting_sc import RankedVotingSC
from .self_refine import SelfRefine


def get_method(
    method_id: str,
    *,
    eviscale_backend: Callable[..., Any] | None = None,
):
    methods = {
        "graph_of_thoughts": GraphOfThoughts,
        "self_refine": SelfRefine,
        "ranked_voting_sc": RankedVotingSC,
        "debate_or_vote": DebateOrVote,
    }
    if method_id == "eviscale":
        return EviScale(backend=eviscale_backend)
    try:
        return methods[method_id]()
    except KeyError as error:
        raise KeyError(f"unknown method: {method_id}") from error


__all__ = ["get_method"]
