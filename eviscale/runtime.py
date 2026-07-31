from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from eviscale.contracts import ExperienceRecord, InferenceInput, ProblemInstance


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
        self.attempts_path = self.directory / "attempts.jsonl"
        self.failures_path = self.directory / "failures.jsonl"
        self.report_path = self.directory / "report.json"

    def write_trace(self, payload: Mapping[str, Any]) -> None:
        with self.trace_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")

    @staticmethod
    def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")

    def write_attempt(self, payload: Mapping[str, Any]) -> None:
        self._append_jsonl(self.attempts_path, payload)

    def write_skip(self, sample_id: str, reason: str) -> None:
        payload = {
            "sample_id": sample_id,
            "skipped": True,
            "skip_reason": reason,
        }
        self.write_trace(payload)
        self._append_jsonl(self.failures_path, payload)

    def write_failures(self, payloads: Sequence[Mapping[str, Any]]) -> None:
        content = "".join(
            json.dumps(payload, ensure_ascii=False, default=str) + "\n"
            for payload in payloads
        )
        self.failures_path.write_text(content, encoding="utf-8")

    def write_report(self, payload: Mapping[str, Any]) -> None:
        self.report_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )


def load_representation_cache(
    path: str | Path,
    *,
    adapter_id: str,
    adapter_version: str,
    schema_version: str,
) -> Mapping[tuple[str, str, str, str], Mapping[str, Any]]:
    cache_path = Path(path)
    if not cache_path.exists():
        return {}
    output = {}
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id = str(row.get("sample_id") or "")
        representation = row.get("representation") or row.get("visual_signature")
        if sample_id and isinstance(representation, dict):
            output[(adapter_id, adapter_version, schema_version, sample_id)] = representation
    return output


def apply_representation_cache(
    problems: Sequence[ProblemInstance],
    cache: Mapping[tuple[str, str, str, str], Mapping[str, Any]],
    *,
    adapter_id: str,
    adapter_version: str,
    schema_version: str,
) -> list[ProblemInstance]:
    output = []
    for problem in problems:
        key = (adapter_id, adapter_version, schema_version, problem.sample_id)
        metadata = dict(problem.metadata)
        if key in cache:
            metadata["visual_signature"] = dict(cache[key])
        output.append(replace(problem, metadata=metadata))
    return output
