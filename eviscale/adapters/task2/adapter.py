from __future__ import annotations

from typing import Any, Mapping

from eviscale.contracts import (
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

    def __init__(self, *, semantic_parser: Any = None) -> None:
        self.dataset_codec = Task2DatasetCodec()
        self.admission_policy = Task2AdmissionPolicy()
        self.semantics_policy = Task2SemanticsPolicy(semantic_parser)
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

    @staticmethod
    def hypothesis_required_keys(source: str) -> set[str]:
        keys = {"answer", "evidence_ids", "claims", "reason"}
        if source == "skill":
            keys.add("skill_uses")
        return keys

    @staticmethod
    def hypothesis_schema(source: str) -> Mapping[str, Any]:
        schema = {
            "answer": "A|B|C|D|E",
            "evidence_ids": ["program-generated-grounded-evidence-id"],
            "claims": [{
                "text": "...",
                "supporting_evidence_ids": ["program-generated-grounded-evidence-id"],
            }],
            "reason": "...",
        }
        if source == "skill":
            schema["answer"] = "A|B|C|D"
            schema["skill_uses"] = [{
                "skill_id": "...",
                "observed_fields": [],
                "operation_result": "...",
                "intermediate_concept": "...",
                "mapped_option": "A|B|C|D",
            }]
        return schema

    @staticmethod
    def should_repair_hypothesis(source: str) -> bool:
        return source == "skill"

    def hypothesis_validator(self, source: str, admission: Any, query: InferenceInput):
        if source != "skill":
            return None
        from .hypotheses import enforce_skill_candidate

        admitted_ids = {
            str(card.get("skill_id") or "") for card in admission.admitted_skills
        }
        allowed_answer_ids = {
            option.option_id for option in query.options if option.option_id != "E"
        }
        return lambda card: enforce_skill_candidate(
            card,
            admitted_skill_ids=admitted_ids,
            allowed_answer_ids=allowed_answer_ids,
        )

    def report_metrics(self, results):
        total = len(results)
        admission_distribution = {"0": 0, "1": 0, "2": 0, "3": 0}
        gate_decisions = {"APPLICABLE": 0, "UNCERTAIN": 0, "REJECT": 0}
        skill_active = 0
        skill_correct = 0
        skill_abstain = 0
        skill_unique = 0
        raw_transfer_count = 0
        raw_current_only_count = 0
        intent_coverage = {}
        for result in results:
            diagnostics = result.admission.get("diagnostics", {})
            raw_mode = str(diagnostics.get("raw", {}).get("raw_mode") or "")
            raw_transfer_count += int(raw_mode == "TRANSFER")
            raw_current_only_count += int(raw_mode == "CURRENT_ONLY")
            admitted_count = min(3, int(diagnostics.get("admitted_count") or 0))
            admission_distribution[str(admitted_count)] += 1
            for decision, count in diagnostics.get("gate_decision_counts", {}).items():
                if decision in gate_decisions:
                    gate_decisions[decision] += int(count)
            card = result.hypotheses.get("skill")
            active = card is not None and card.locked_answer is not None
            skill_active += int(active)
            skill_abstain += int(not active)
            gold = result.gold_answer.answer_id if result.gold_answer else None
            skill_answer = card.locked_answer.answer_id if active else None
            skill_correct += int(skill_answer is not None and skill_answer == gold)
            other_answers = {
                hypothesis.locked_answer.answer_id
                for source, hypothesis in result.hypotheses.items()
                if source != "skill" and hypothesis.locked_answer is not None
            }
            skill_unique += int(skill_answer == gold and gold not in other_answers)
            intent = str(diagnostics.get("question_intent") or "unknown")
            row = intent_coverage.setdefault(intent, {"samples": 0, "skill_active": 0})
            row["samples"] += 1
            row["skill_active"] += int(active)
        rate = lambda value: value / total if total else 0.0
        return {
            "skill_retrieval_count": sum(
                int(result.admission.get("diagnostics", {}).get("retrieved_count") or 0)
                for result in results
            ),
            "skill_gate_decision_counts": gate_decisions,
            "skill_admission_count_distribution": admission_distribution,
            "skill_active_count": skill_active,
            "skill_active_coverage": rate(skill_active),
            "skill_candidate_accuracy": skill_correct / skill_active if skill_active else 0.0,
            "skill_abstain_count": skill_abstain,
            "skill_abstain_rate": rate(skill_abstain),
            "skill_unique_correct_count": skill_unique,
            "raw_transfer_count": raw_transfer_count,
            "raw_current_only_count": raw_current_only_count,
            "raw_current_only_rate": rate(raw_current_only_count),
            "intent_to_skill_coverage": intent_coverage,
        }
