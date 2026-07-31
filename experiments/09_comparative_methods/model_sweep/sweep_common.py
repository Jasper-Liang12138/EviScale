from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_value(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(value).encode()).hexdigest()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()


def latest_by_sample(rows: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    result: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        result[str(row["sample_id"])] = row
    return result


def parse_answer(text: str) -> Optional[str]:
    patterns = [
        r"(?i)ANSWER\s*:\s*([A-E])\b",
        r"(?i)(?:final|best|correct) answer\s*(?:is|:)\s*\**([A-E])\b",
        r"(?i)\\boxed\s*\{\s*([A-E])\s*\}",
    ]
    for pattern in patterns:
        found = re.findall(pattern, str(text or ""))
        if found:
            return found[-1].upper()
    cleaned = str(text or "").strip().upper()
    return cleaned if cleaned in {"A", "B", "C", "D", "E"} else None


def model_slug(model: str) -> str:
    return model.replace("/", "__").replace(":", "_")
