from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Generic, Iterable, Mapping, Optional, TypeVar


QueryT = TypeVar("QueryT")
ItemT = TypeVar("ItemT")


@dataclass(frozen=True)
class RetrievalChannel(Generic[QueryT, ItemT]):
    name: str
    weight: float
    scorer: Callable[[QueryT, ItemT], float]
    enabled: bool = True

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("retrieval channel name must not be empty")
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("retrieval channel weight must be finite and non-negative")


@dataclass(frozen=True)
class RetrievalResult(Generic[ItemT]):
    item: ItemT
    score: float
    rank: int
    channel_scores: Mapping[str, float]


class WeightedRetriever(Generic[QueryT, ItemT]):
    def __init__(self, channels: Iterable[RetrievalChannel[QueryT, ItemT]]):
        active_channels = tuple(
            channel for channel in channels if channel.enabled and channel.weight > 0
        )
        names = [channel.name for channel in active_channels]
        if len(names) != len(set(names)):
            raise ValueError("enabled retrieval channel names must be unique")
        if not active_channels:
            raise ValueError("at least one enabled retrieval channel must have positive weight")
        max_weight = max(channel.weight for channel in active_channels)
        scaled_weights = {
            channel.name: channel.weight / max_weight
            for channel in active_channels
        }
        total_scaled_weight = math.fsum(scaled_weights.values())
        self._channels = active_channels
        self._normalized_weights = {
            channel.name: scaled_weights[channel.name] / total_scaled_weight
            for channel in active_channels
        }

    @property
    def normalized_weights(self) -> Dict[str, float]:
        return dict(self._normalized_weights)

    def retrieve(
        self,
        query: QueryT,
        items: Iterable[ItemT],
        *,
        limit: Optional[int] = None,
    ) -> list[RetrievalResult[ItemT]]:
        if limit is not None and limit < 0:
            raise ValueError("retrieval limit must be non-negative")

        scored_items = []
        for input_index, item in enumerate(items):
            channel_scores = {
                channel.name: float(channel.scorer(query, item))
                for channel in self._channels
            }
            if not all(math.isfinite(score) for score in channel_scores.values()):
                raise ValueError("retrieval channel scores must be finite")
            try:
                score = math.fsum(
                    self._normalized_weights[name] * channel_score
                    for name, channel_score in channel_scores.items()
                )
            except OverflowError as exc:
                raise ValueError("retrieval aggregate score must be finite") from exc
            if not math.isfinite(score):
                raise ValueError("retrieval aggregate score must be finite")
            scored_items.append((score, input_index, item, channel_scores))

        scored_items.sort(key=lambda row: (-row[0], row[1]))
        results = [
            RetrievalResult(
                item=item,
                score=score,
                rank=rank,
                channel_scores=channel_scores,
            )
            for rank, (score, _, item, channel_scores) in enumerate(scored_items, start=1)
        ]
        return results if limit is None else results[:limit]
