from __future__ import annotations

import json
import re


_TERMINAL_PATTERNS = (
    re.compile(
        r"(?i)\b(?:final\s+answer|answer|final)\s*(?:is|:|=)?\s*[\(\[]?([A-E])[\)\]]?\b"
    ),
    re.compile(r"(?i)^\s*[\(\[]?([A-E])[\)\]]?[\s\.,!]*$"),
    re.compile(r"(?i)\(([A-E])\)"),
)


def parse_answer(text: str, option_count: int) -> str | None:
    if option_count not in {4, 5}:
        raise ValueError("option_count must be four or five")
    allowed = set("ABCDE"[:option_count])
    stripped = str(text or "").strip()
    if not stripped:
        return None
    try:
        value = json.loads(stripped)
    except (json.JSONDecodeError, TypeError):
        value = None
    if isinstance(value, dict):
        answer = str(value.get("answer") or "").strip().upper()
        return answer if answer in allowed else None
    for pattern in _TERMINAL_PATTERNS:
        matches = pattern.findall(stripped)
        if matches:
            answer = matches[-1].upper()
            return answer if answer in allowed else None
    return None
