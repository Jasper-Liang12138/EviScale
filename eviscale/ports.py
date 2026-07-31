from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Protocol, Sequence, Set, runtime_checkable

from .contracts import (
    AdmittedExperience,
    AnswerValue,
    CandidateExpression,
    ExperienceRecord,
    InferenceInput,
    ProblemInstance,
    TaskCapabilities,
)


@runtime_checkable
class DatasetCodec(Protocol):
    def load(self, source: str | Path) -> Iterable[ProblemInstance]: ...

    def dump(self, instances: Iterable[ProblemInstance], destination: str | Path) -> None: ...


@runtime_checkable
class AdmissionPolicy(Protocol):
    def admit(
        self,
        query: InferenceInput,
        experiences: Sequence[ExperienceRecord],
    ) -> Sequence[AdmittedExperience]: ...


@runtime_checkable
class SemanticsPolicy(Protocol):
    def analyze(self, query: InferenceInput) -> Mapping[str, Any]: ...


@runtime_checkable
class EvidencePolicy(Protocol):
    def assess(
        self,
        query: InferenceInput,
        candidates: Sequence[CandidateExpression],
    ) -> Mapping[str, Any]: ...


@runtime_checkable
class TaskAdapter(Protocol):
    @property
    def identity(self) -> str: ...

    @property
    def capabilities(self) -> TaskCapabilities: ...

    @property
    def dataset_codec(self) -> DatasetCodec: ...

    @property
    def admission_policy(self) -> AdmissionPolicy: ...

    @property
    def semantics_policy(self) -> SemanticsPolicy: ...

    @property
    def evidence_policy(self) -> EvidencePolicy: ...

    def to_problem(self, record: Mapping[str, Any]) -> ProblemInstance: ...

    def format_input(self, query: InferenceInput) -> Mapping[str, Any]: ...

    def parse_answer(self, payload: Mapping[str, Any], query: InferenceInput) -> AnswerValue: ...


def validate_task_adapter(adapter: Any) -> None:
    if not isinstance(adapter, TaskAdapter):
        raise TypeError("adapter must conform to TaskAdapter")

    nested_protocols = (
        ("dataset_codec", DatasetCodec),
        ("admission_policy", AdmissionPolicy),
        ("semantics_policy", SemanticsPolicy),
        ("evidence_policy", EvidencePolicy),
    )
    for component_name, component_protocol in nested_protocols:
        if not isinstance(getattr(adapter, component_name), component_protocol):
            raise TypeError(
                f"adapter {component_name} must conform to {component_protocol.__name__}"
            )


@runtime_checkable
class StructuredVLMClient(Protocol):
    def generate_json(
        self,
        *,
        prompt: str,
        system: str,
        image_paths: Iterable[str],
        max_tokens: int,
        retry_max_tokens: int | None = None,
        required_keys: Set[str],
        repair_prompt: str | None = None,
        response_schema: Mapping[str, Any] | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 13,
    ) -> Any: ...

    def call_stats(self) -> Dict[str, Any]: ...


@runtime_checkable
class ExperienceStore(Protocol):
    def list_for(self, query: InferenceInput) -> Sequence[ExperienceRecord]: ...


@runtime_checkable
class SkillStore(Protocol):
    def list_for(self, query: InferenceInput) -> Sequence[Mapping[str, Any]]: ...


@runtime_checkable
class ArtifactWriter(Protocol):
    def write_trace(self, payload: Mapping[str, Any]) -> None: ...

    def write_report(self, payload: Mapping[str, Any]) -> None: ...
