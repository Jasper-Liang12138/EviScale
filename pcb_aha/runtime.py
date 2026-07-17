from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from pcb_aha.contracts import ExperienceRecord, InferenceInput


class MemoryExperienceStore:
    def __init__(self, records: Iterable[ExperienceRecord]) -> None:
        self._records = tuple(records)

    def list_for(self, query: InferenceInput) -> Sequence[ExperienceRecord]:
        return self._records


class SkillBankStore:
    def __init__(self, path: str | Path) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        skills = payload.get("skills", []) if isinstance(payload, dict) else []
        if not isinstance(skills, list):
            raise ValueError("skill bank must contain a skills list")
        self._skills = tuple(row for row in skills if isinstance(row, dict))

    def list_for(self, query: InferenceInput) -> Sequence[Mapping[str, Any]]:
        return self._skills


class JsonArtifactWriter:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.trace_path = self.directory / "trace.jsonl"
        self.report_path = self.directory / "report.json"

    def write_trace(self, payload: Mapping[str, Any]) -> None:
        with self.trace_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")

    def write_report(self, payload: Mapping[str, Any]) -> None:
        self.report_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
