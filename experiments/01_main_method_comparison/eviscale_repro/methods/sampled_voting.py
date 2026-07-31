from __future__ import annotations

import hashlib
from collections import Counter
from typing import Iterable


def derived_seed(value: str) -> int:
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:4], "big") & 0x7FFFFFFF


def plurality(
    answers: Iterable[str | None],
    *,
    tie_key: str,
) -> tuple[str | None, dict[str, int], tuple[str, ...]]:
    counts = Counter(answer for answer in answers if answer)
    maximum = max(counts.values(), default=0)
    winners = tuple(sorted(answer for answer, count in counts.items() if count == maximum))
    if not winners:
        return None, dict(counts), winners
    index = int.from_bytes(
        hashlib.sha256(tie_key.encode("utf-8")).digest()[:8], "big"
    ) % len(winners)
    return winners[index], dict(counts), winners
