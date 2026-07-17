from __future__ import annotations

from typing import Any, Mapping

from pcb_aha.contracts import (
    AnswerMode,
    AnswerValue,
    InferenceInput,
    Modality,
    ProblemInstance,
    TaskCapabilities,
)

from .admission import Task2AdmissionPolicy
from .codec import Task2DatasetCodec, problem_from_record
from .evidence import Task2EvidencePolicy
from .semantics import Task2SemanticsPolicy
from .prompts import ANSWER_SCHEMA, DOMAIN_NAME, EVIDENCE_RUBRIC


class Task2Adapter:
    identity = "pcb_bench.task2"
    version = "v4.2"
    capabilities = TaskCapabilities(
        modalities=(Modality.TEXT, Modality.IMAGE),
        answer_mode=AnswerMode.MULTIPLE_CHOICE,
    )

    def __init__(self) -> None:
        self.dataset_codec = Task2DatasetCodec()
        self.admission_policy = Task2AdmissionPolicy()
        self.semantics_policy = Task2SemanticsPolicy()
        self.evidence_policy = Task2EvidencePolicy()

    def to_problem(self, record: Mapping[str, Any]) -> ProblemInstance:
        return problem_from_record(record)

    def format_input(self, query: InferenceInput) -> Mapping[str, Any]:
        return {
            "question": query.question,
            "options": tuple(
                (option.option_id, option.content) for option in query.options
            ),
            "media_paths": tuple(asset.uri for asset in query.media_assets),
        }

    def parse_answer(
        self,
        payload: Mapping[str, Any],
        query: InferenceInput,
    ) -> AnswerValue:
        answer_id = self.semantics_policy.normalize_answer(payload.get("answer"))
        if answer_id is None:
            raise ValueError("Task2 answer must be one of A-E")
        if answer_id == "E" and payload.get("allow_e") is False:
            raise ValueError("Task2 E answer is not allowed in this source")
        option_by_id = {option.option_id: option for option in query.options}
        option = option_by_id.get(answer_id)
        if option is None:
            raise ValueError(f"Task2 answer is absent from current options: {answer_id}")
        return AnswerValue.for_option(option)

    def prompt_context(
        self, role: str, query: InferenceInput
    ) -> Mapping[str, Any]:
        return {
            "domain": DOMAIN_NAME,
            "role": role,
            "answer_schema": ANSWER_SCHEMA,
            "evidence_rubric": EVIDENCE_RUBRIC,
            "evidence_dimensions": list(self.evidence_policy.evidence_dimensions),
        }

    def bind_runtime(self, client: Any, config: Any) -> None:
        self.admission_policy.bind_runtime(client, config)
