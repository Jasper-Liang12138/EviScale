from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, List, Mapping, Optional

from pcb_aha.contracts import (
    AnswerMode,
    AnswerOption,
    AnswerValue,
    MediaAsset,
    Modality,
    ProblemInstance,
    TaskCapabilities,
)


TASK2_CAPABILITIES = TaskCapabilities(
    modalities=(Modality.TEXT, Modality.IMAGE),
    answer_mode=AnswerMode.MULTIPLE_CHOICE,
)


def _options(value: Any) -> tuple[AnswerOption, ...]:
    rows = value.items() if isinstance(value, Mapping) else value or ()
    output = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            raise ValueError("Task2 options must contain [option_id, content] pairs")
        output.append(AnswerOption(str(row[0]).strip().upper(), str(row[1])))
    return tuple(output)


def problem_from_record(row: Mapping[str, Any]) -> ProblemInstance:
    options = _options(row.get("options") or row.get("Options"))
    answer_id = str(
        row.get("answer") if "answer" in row else row.get("Answer") or ""
    ).strip().upper()
    option_by_id = {option.option_id: option for option in options}
    gold_answer = (
        AnswerValue.for_option(option_by_id[answer_id])
        if answer_id in option_by_id
        else None
    )
    image_path = str(row.get("image_path") or row.get("ImagePath") or "")
    media_assets = (
        (MediaAsset("image-1", Modality.IMAGE, image_path),)
        if image_path
        else ()
    )
    return ProblemInstance(
        sample_id=str(row.get("sample_id") or row.get("Id") or ""),
        task=str(row.get("task") or "task2"),
        question=str(row.get("question") or row.get("Question") or ""),
        capabilities=TASK2_CAPABILITIES,
        media_assets=media_assets,
        options=options,
        gold_answer=gold_answer,
        split=str(row.get("split") or ""),
        metadata={"question_type": str(row.get("question_type") or "choice")},
    )


def load_manifest(path: str | Path) -> List[ProblemInstance]:
    instances: List[ProblemInstance] = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                instances.append(problem_from_record(json.loads(line)))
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
        if question_type and sample.metadata.get("question_type") != question_type:
            continue
        selected.append(sample)
        if limit is not None and len(selected) >= limit:
            break
    return selected


class Task2DatasetCodec:
    def load(self, source: str | Path) -> List[ProblemInstance]:
        return load_manifest(source)

    def dump(
        self,
        instances: Iterable[ProblemInstance],
        destination: str | Path,
    ) -> None:
        rows = (
            json.dumps(instance.to_dict(), ensure_ascii=False) + "\n"
            for instance in instances
        )
        Path(destination).write_text("".join(rows), encoding="utf-8")
