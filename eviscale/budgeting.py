from __future__ import annotations

import json
import math
from typing import Any, Iterable


def estimate_text_tokens(value: Any) -> int:
    text = value if isinstance(value, str) else json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), default=str
    )
    return max(1, math.ceil(len(text.encode("utf-8")) / 3))


def dedupe_text_rows(rows: Iterable[Any]) -> list[Any]:
    seen: set[str] = set()
    output = []
    for row in rows:
        key = json.dumps(row, ensure_ascii=False, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        output.append(row)
    return output


def ea_gate_output_tokens(item_count: int) -> int:
    return min(800, max(400, int(item_count) * 100))


def evidence_fusion_output_tokens(evidence_count: int) -> int:
    return min(800, max(300, int(evidence_count) * 50))


def clause_verifier_output_tokens(clause_count: int) -> int:
    return min(1600, max(600, int(clause_count) * 80))
