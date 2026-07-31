from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from eviscale.contracts import (
    AdmittedExperience,
    AnswerMode,
    AnswerValue,
    CandidateExpression,
    ClauseLogic,
    ExperienceRecord,
    InferenceInput,
    Modality,
    OptionClause,
    ProblemInstance,
    TaskCapabilities,
    TransferCriterion,
)


class ReferenceTextQACodec:
    def load(self, source: str | Path) -> Iterable[ProblemInstance]:
        for line in Path(source).read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield ReferenceTextQAAdapter().to_problem(json.loads(line))

    def dump(
        self, instances: Iterable[ProblemInstance], destination: str | Path
    ) -> None:
        Path(destination).write_text(
            "".join(
                json.dumps(instance.to_dict(), ensure_ascii=False) + "\n"
                for instance in instances
            ),
            encoding="utf-8",
        )


class ReferenceTextQAAdmissionPolicy:
    def admit(
        self,
        query: InferenceInput,
        experiences: Sequence[ExperienceRecord],
    ) -> Sequence[AdmittedExperience]:
        return tuple(
            AdmittedExperience(
                experience,
                (TransferCriterion("reference_text_overlap", 1.0),),
                1.0,
            )
            for experience in experiences[:1]
        )


class ReferenceTextQASemanticsPolicy:
    def analyze(self, query: InferenceInput) -> Mapping[str, Any]:
        return {"polarity": "SELECT_TRUE", "expression": "ATOMIC"}

    def compile_expressions(
        self,
        query: InferenceInput,
        candidates: Sequence[CandidateExpression],
    ) -> Mapping[str, CandidateExpression]:
        return {
            candidate.answer.answer_id: candidate
            for candidate in candidates
            if candidate.answer is not None
        }


class ReferenceTextQAEvidencePolicy:
    def assess(
        self,
        query: InferenceInput,
        candidates: Sequence[CandidateExpression],
    ) -> Mapping[str, Any]:
        return {"candidate_count": len(candidates)}


class ReferenceTextQAAdapter:
    identity = "reference.text_qa"
    version = "1"
    capabilities = TaskCapabilities(
        modalities=(Modality.TEXT,), answer_mode=AnswerMode.FREE_FORM
    )

    def __init__(self) -> None:
        self.dataset_codec = ReferenceTextQACodec()
        self.admission_policy = ReferenceTextQAAdmissionPolicy()
        self.semantics_policy = ReferenceTextQASemanticsPolicy()
        self.evidence_policy = ReferenceTextQAEvidencePolicy()

    def to_problem(self, record: Mapping[str, Any]) -> ProblemInstance:
        gold = record.get("gold_answer")
        if isinstance(gold, Mapping):
            gold_answer = AnswerValue.from_dict(dict(gold))
        elif gold is None:
            gold_answer = None
        else:
            gold_answer = AnswerValue.for_qa(str(gold))
        return ProblemInstance(
            sample_id=str(record["sample_id"]),
            task=str(record.get("task") or self.identity),
            question=str(record["question"]),
            capabilities=self.capabilities,
            gold_answer=gold_answer,
            split=str(record.get("split") or ""),
            metadata=dict(record.get("metadata") or {}),
        )

    def format_input(self, query: InferenceInput) -> Mapping[str, Any]:
        return {"question": query.question, "media_paths": ()}

    def parse_answer(
        self, payload: Mapping[str, Any], query: InferenceInput
    ) -> AnswerValue:
        answer = str(payload.get("answer") or "").strip()
        if not answer:
            raise ValueError("text QA answer must not be empty")
        return AnswerValue.for_qa(answer)

    def prompt_context(
        self, role: str, query: InferenceInput
    ) -> Mapping[str, Any]:
        return {"answer_mode": "free_form", "role": role}
