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

    @staticmethod
    def hypothesis_required_keys(source: str) -> set[str]:
        keys = {"answer", "observations", "claims"}
        if source == "skill":
            keys.add("skill_uses")
        return keys

    @staticmethod
    def hypothesis_schema(source: str) -> Mapping[str, Any]:
        schema = {
            "answer": "A|B|C|D|E",
            "observations": [{"id": "O1", "text": "...", "dimension": "..."}],
            "claims": [{"id": "C1", "text": "...", "supports": ["O1"]}],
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

    def hypothesis_validator(self, source: str, admission: Any):
        if source != "skill":
            return None
        from .hypotheses import enforce_skill_candidate

        admitted_ids = {
            str(card.get("skill_id") or "") for card in admission.admitted_skills
        }
        decision_ids = {
            str(card.get("skill_id") or "")
            for card in admission.admitted_skills
            if str(card.get("skill_kind") or "").upper() == "DECISION_PROGRAM"
        }
        return lambda card: enforce_skill_candidate(
            card,
            admitted_skill_ids=admitted_ids,
            decision_skill_ids=decision_ids,
        )

    def report_metrics(self, results):
        total = len(results)

        def answer_id(result, source):
            card = result.hypotheses.get(source)
            return card.locked_answer.answer_id if card and card.locked_answer else None

        baseline_raw_oracle = 0
        skill_unique = 0
        skill_baseline_agreement = 0
        skill_raw_agreement = 0
        decision_active = 0
        primitive_only = 0
        skill_e = 0
        all_e = 0
        duplicate_count = 0
        intent_coverage = {}
        oracle_miss_cases = []
        for result in results:
            gold = result.gold_answer.answer_id if result.gold_answer else None
            baseline = answer_id(result, "baseline")
            raw = answer_id(result, "raw")
            skill = answer_id(result, "skill")
            if gold in {baseline, raw}:
                baseline_raw_oracle += 1
            if skill == gold and gold not in {baseline, raw}:
                skill_unique += 1
            skill_baseline_agreement += int(skill is not None and skill == baseline)
            skill_raw_agreement += int(skill is not None and skill == raw)
            skill_e += int(skill == "E")
            active = [value for value in (baseline, raw, skill) if value is not None]
            all_e += int(bool(active) and set(active) == {"E"})
            admitted_types = result.admission.get("admitted_skill_types", [])
            decision_active += int("DECISION_PROGRAM" in admitted_types)
            primitive_only += int(
                bool(admitted_types)
                and "DECISION_PROGRAM" not in admitted_types
                and "VISUAL_PRIMITIVE" in admitted_types
            )
            intent = str(result.admission.get("question_intent") or "unknown")
            intent_coverage.setdefault(intent, {"samples": 0, "skill_active": 0})
            intent_coverage[intent]["samples"] += 1
            intent_coverage[intent]["skill_active"] += int(skill is not None)
            duplicate_count += int(result.admission.get("duplicate_skill_id_count") or 0)
            if gold is not None and gold not in set(active):
                oracle_miss_cases.append({"sample_id": result.sample_id, "gold": gold})
        rate = lambda value: value / total if total else 0.0
        return {
            "baseline_raw_oracle": rate(baseline_raw_oracle),
            "skill_unique_correct_count": skill_unique,
            "skill_marginal_oracle_gain": rate(skill_unique),
            "skill_answer_agreement_with_baseline": rate(skill_baseline_agreement),
            "skill_answer_agreement_with_raw": rate(skill_raw_agreement),
            "decision_skill_activation_rate": rate(decision_active),
            "primitive_only_admission_count": primitive_only,
            "skill_e_count": skill_e,
            "all_e_candidate_count": all_e,
            "duplicate_skill_id_count": duplicate_count,
            "intent_to_skill_coverage": intent_coverage,
            "oracle_miss_cases": oracle_miss_cases,
        }
