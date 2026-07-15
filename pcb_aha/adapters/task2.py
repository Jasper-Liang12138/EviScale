"""PCB-Bench Task2 manifest adapter for the task-agnostic AHA contracts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional

from pcb_aha.contracts import ProblemInstance


def load_manifest(path: Path) -> List[ProblemInstance]:
    instances: List[ProblemInstance] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            instances.append(ProblemInstance(
                sample_id=str(row.get("sample_id") or row.get("Id") or ""),
                question=str(row.get("question") or row.get("Question") or ""),
                options=row.get("options") or row.get("Options") or [],
                image_path=str(row.get("image_path") or row.get("ImagePath") or ""),
                answer=row.get("answer") if "answer" in row else row.get("Answer"),
                split=str(row.get("split") or ""),
                task=str(row.get("task") or "task2"),
                question_type=str(row.get("question_type") or "choice"),
            ))
    return instances


def filter_samples(
    samples: Iterable[ProblemInstance],
    split: Optional[str] = None,
    task: Optional[str] = None,
    question_type: Optional[str] = None,
    limit: Optional[int] = None,
) -> List[ProblemInstance]:
    selected: List[ProblemInstance] = []
    for sample in samples:
        if split and sample.split != split:
            continue
        if task and sample.task != task:
            continue
        if question_type and sample.question_type != question_type:
            continue
        selected.append(sample)
        if limit is not None and len(selected) >= limit:
            break
    return selected
