from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class Sample:
    sample_id: str
    question: str
    options: tuple[str, ...]
    answer: str
    image_path: Path
    split: str

    @property
    def option_count(self) -> int:
        return len(self.options)


def _rows(path: Path) -> Iterable[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"line {line_number} must contain an object")
            yield row
        return
    document = json.loads(text)
    rows = document.get("samples") if isinstance(document, dict) else document
    if not isinstance(rows, list):
        raise ValueError("dataset JSON must be a list or contain a samples list")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("every dataset row must be an object")
        yield row


def load_samples(
    path: Path,
    image_root: Path,
    *,
    require_images: bool = True,
) -> tuple[Sample, ...]:
    samples: list[Sample] = []
    seen: set[str] = set()
    for row in _rows(path):
        sample_id = str(row.get("sample_id") or row.get("id") or "").strip()
        question = str(row.get("question") or "").strip()
        raw_options = row.get("options")
        answer = str(row.get("answer") or "").strip().upper()
        image_value = str(row.get("image") or row.get("image_path") or "").strip()
        split = str(row.get("split") or "").strip().lower()
        if not sample_id or sample_id in seen:
            raise ValueError("sample IDs must be non-empty and unique")
        if not question or not isinstance(raw_options, list):
            raise ValueError(f"sample {sample_id} lacks question or options")
        options = tuple(str(option) for option in raw_options)
        if len(options) not in {4, 5}:
            raise ValueError(f"sample {sample_id} must have four or five options")
        allowed = tuple(chr(ord("A") + index) for index in range(len(options)))
        if answer not in allowed:
            raise ValueError(f"sample {sample_id} has an invalid gold answer")
        if split not in {"val", "test", "synthetic"}:
            raise ValueError(f"sample {sample_id} has an invalid split")
        image_path = (image_root / image_value).resolve()
        if require_images and not image_path.is_file():
            raise ValueError(f"sample {sample_id} image is missing")
        seen.add(sample_id)
        samples.append(
            Sample(
                sample_id=sample_id,
                question=question,
                options=options,
                answer=answer,
                image_path=image_path,
                split=split,
            )
        )
    return tuple(samples)
