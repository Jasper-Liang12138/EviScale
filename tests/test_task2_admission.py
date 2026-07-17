import unittest
from copy import deepcopy
from types import SimpleNamespace

from pcb_aha.adapters.task2.admission import Task2AdmissionPolicy
from pcb_aha.contracts import (
    AdmissionMode,
    AnswerMode,
    AnswerOption,
    AnswerValue,
    ExperienceRecord,
    FailureBoundaryStatus,
    GateDecision,
    InferenceInput,
    TaskCapabilities,
)
from pcb_aha.adapters.task2.contracts import SkillAdmissionAudit, SkillKind
from pcb_aha.ports import AdmissionPolicy


_FROZEN = Task2AdmissionPolicy()
frozen_deduplicate_skill_cards = _FROZEN.deduplicate_skill_cards
frozen_duplicate_skill_id_count = _FROZEN.duplicate_skill_id_count
frozen_filter_visual_case = _FROZEN.filter_visual_case
frozen_forced_admission_score = _FROZEN.forced_admission_score
frozen_infer_question_intent = _FROZEN.infer_question_intent
frozen_normalize_skill_text = _FROZEN.normalize_skill_text
frozen_parse_skill_gate_audits = _FROZEN.parse_skill_gate_audits
frozen_prepare_admitted_skill_cards = _FROZEN.prepare_admitted_skill_cards
frozen_retrieve_skill_cards = _FROZEN.retrieve_skill_cards
frozen_retrieve_visual_case = _FROZEN.retrieve_visual_case
frozen_select_diverse_skills = _FROZEN.select_diverse_skills
frozen_select_skills_with_forced = _FROZEN.select_skills_with_forced
frozen_similarity = _FROZEN.similarity


class Task2AdmissionPolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = Task2AdmissionPolicy()

    def test_normalization_deduplication_and_similarity_match_frozen(self):
        rows = [
            {
                "skill_id": "same",
                "metadata": {"visual_operation": [" Inspect  Pins "]},
                "validation": {"heldout_samples": 1},
            },
            {
                "skill_id": "same",
                "metadata": {"visual_operation": ["inspect pins"]},
                "validation": {"heldout_samples": 2, "skill_answer_accuracy": 0.8},
            },
            {
                "skill_id": "duplicate-procedure",
                "metadata": {"visual_operation": ["inspect pins"]},
            },
            {
                "skill_id": "unique",
                "metadata": {"intermediate_concept": {"package": "DIP"}},
            },
            {"metadata": {"intermediate_concept": "missing id"}},
            "not-a-card",
        ]
        values = [None, "  MIXED\n spacing ", {"b": 2, "a": 1}, ["A", "B"]]
        for value in values:
            self.assertEqual(self.policy.normalize_skill_text(value), frozen_normalize_skill_text(value))
        self.assertEqual(
            self.policy.deduplicate_skill_cards(deepcopy(rows)),
            frozen_deduplicate_skill_cards(deepcopy(rows)),
        )
        self.assertEqual(
            self.policy.duplicate_skill_id_count(deepcopy(rows)),
            frozen_duplicate_skill_id_count(deepcopy(rows)),
        )
        for left, right in [
            ({"pins": [1, 2]}, {"pins": [2, 3]}),
            ("SOIC-8 package", "package SOIC 8"),
            (None, "package"),
        ]:
            self.assertEqual(self.policy.similarity(left, right), frozen_similarity(left, right))

    def test_question_intents_match_frozen(self):
        cases = [
            ("Which routing pattern is shown?", [], "routing"),
            ("What is this component used for?", [], "application_function"),
            ("Which category does it belong to?", [], "component_family"),
            ("Which component is present?", [["A", "left"], ["B", "right"]], "relational_structure"),
            ("Identify the package.", [], "package_recognition"),
        ]
        for question, options, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(
                    self.policy.infer_question_intent(question, options),
                    frozen_infer_question_intent(question, options),
                )
                self.assertEqual(expected, self.policy.infer_question_intent(question, options))

    def test_raw_retrieval_matches_weights_and_stable_first_tie(self):
        current = SimpleNamespace(
            sample_id="q", image_path="q.png", question="package", options=[["A", "DIP"]]
        )
        first = SimpleNamespace(
            sample_id="first", image_path="1.png", question="package",
            options=[["A", "DIP"]], answer="A",
        )
        second = SimpleNamespace(
            sample_id="second", image_path="2.png", question="package",
            options=[["A", "DIP"]], answer="B",
        )
        same_image = SimpleNamespace(
            sample_id="same-image", image_path="q.png", question="package",
            options=[["A", "DIP"]], answer="C",
        )
        signatures = {
            "q": {"pin_layout": "dual inline"},
            "first": {"pin_layout": "dual inline"},
            "second": {"pin_layout": "dual inline"},
            "same-image": {"pin_layout": "dual inline"},
        }
        expected = frozen_retrieve_visual_case(current, [same_image, first, second], signatures)
        actual = self.policy.retrieve_visual_case(current, [same_image, first, second], signatures)
        self.assertEqual(actual, expected)
        self.assertEqual(actual[0].sample_id, "first")
        self.assertEqual(actual[1]["retrieval"], {
            "score": 1.0, "visual": 1.0, "intent": 1.0, "options": 1.0,
        })

    def test_skill_retrieval_matches_formulas_quotas_ties_and_card_shape(self):
        skills = []
        for index in range(1, 5):
            for kind, prefix in (("DECISION_PROGRAM", "D"), ("VISUAL_PRIMITIVE", "P")):
                skills.append({
                    "skill_id": f"{prefix}{index}",
                    "metadata": {
                        "skill_kind": kind,
                        "question_intent": "package_recognition",
                        "visual_pattern": {"pin_layout": "dual inline"},
                        "intermediate_concept": f"{prefix}-{index}",
                    },
                    "validation": {"heldout_samples": 10 - index},
                })
        actual = self.policy.retrieve_skill_cards(
            {"skills": skills}, {"pin_layout": "dual inline"}, top_k=6,
            question="Identify package", options=[["A", "DIP"]],
        )
        expected = frozen_retrieve_skill_cards(
            {"skills": skills}, {"pin_layout": "dual inline"}, top_k=6,
            question="Identify package", options=[["A", "DIP"]],
        )
        self.assertEqual(actual, expected)
        self.assertEqual([row["skill_id"] for row in actual], ["D1", "D2", "D3", "P1", "P2", "P3"])
        self.assertEqual(set(actual[0]), {
            "skill_id", "schema_match_score", "retrieval_score", "retrieval_rank",
            "intent_match_score", "option_match_score", "skill_kind", "question_intent",
            "primitive_type", "visual_pattern", "input_requirements", "visual_operation",
            "intermediate_concept", "option_conditioned", "option_semantics",
            "hard_negative_boundaries", "option_mapping_schema",
        })

    def test_raw_transfer_filtering_matches_frozen_dataclass(self):
        case = {
            "sample_id": "old", "image_path": "old.png", "question": "old question",
            "options": [["A", "DIP"]], "answer": "A",
            "visual_signature": {"pin_count": "8"}, "retrieval": {"score": 0.9},
        }
        for audit in [
            {
                "same_question_intent": "partial", "same_visual_pattern": "yes",
                "same_option_semantics": "no", "transfer_decision": "use",
            },
            {"same_question_intent": "invalid", "transfer_decision": "fallback"},
        ]:
            self.assertEqual(
                self.policy.filter_visual_case(deepcopy(case), deepcopy(audit)),
                frozen_filter_visual_case(deepcopy(case), deepcopy(audit)),
            )

    def test_gate_parsing_and_selection_match_frozen_dataclasses(self):
        cards = [
            {
                "skill_id": "D1", "skill_kind": "DECISION_PROGRAM",
                "schema_match_score": 0.6, "retrieval_rank": 2,
            },
            {
                "skill_id": "D2", "skill_kind": "DECISION_PROGRAM",
                "schema_match_score": 0.8, "retrieval_rank": 1,
            },
            {
                "skill_id": "P1", "skill_kind": "VISUAL_PRIMITIVE",
                "schema_match_score": 0.7, "retrieval_rank": 3,
            },
        ]
        payload = {"gate_results": [
            {
                "skill_id": "D1", "gate_decision": "APPLICABLE",
                "failure_boundary_status": "TRIGGERED", "matched_visual_fields": ["pins"],
                "question_relevance": "yes", "required_evidence_present": "partial",
                "option_mapping_possible": "yes", "visual_pattern_match": "yes",
                "violated_failure_boundaries": ["blurred"],
            },
            {
                "skill_id": "D2", "gate_decision": "invalid",
                "failure_boundary_status": "invalid", "matched_visual_fields": ["layout"],
            },
            {
                "skill_id": "P1", "gate_decision": "APPLICABLE",
                "failure_boundary_status": "CLEAR", "matched_visual_fields": ["pins"],
                "question_relevance": "yes", "required_evidence_present": "yes",
                "option_mapping_possible": "yes", "visual_pattern_match": "yes",
            },
        ]}
        expected_audits = frozen_parse_skill_gate_audits(deepcopy(payload), deepcopy(cards))
        actual_audits = self.policy.parse_skill_gate_audits(deepcopy(payload), deepcopy(cards))
        self.assertEqual(actual_audits, expected_audits)
        self.assertEqual(actual_audits[0].gate_decision, GateDecision.REJECT)
        self.assertEqual(actual_audits[1].failure_boundary_status, FailureBoundaryStatus.UNKNOWN)

        self.assertEqual(
            self.policy.select_diverse_skills(deepcopy(actual_audits), limit=3),
            frozen_select_diverse_skills(deepcopy(expected_audits), limit=3),
        )
        self.assertEqual(
            self.policy.select_skills_with_forced(deepcopy(actual_audits), limit=3),
            frozen_select_skills_with_forced(deepcopy(expected_audits), limit=3),
        )
        for audit in actual_audits:
            self.assertEqual(
                self.policy.forced_admission_score(audit),
                frozen_forced_admission_score(audit),
            )

    def test_forced_selection_and_admitted_card_preparation_match_frozen(self):
        cards = [
            {
                "skill_id": "D1", "skill_kind": "DECISION_PROGRAM",
                "schema_match_score": 0.6, "retrieval_rank": 2,
                "primitive_type": "component_identity", "visual_operation": ["inspect"],
                "intermediate_concept": "must be removed when forced",
            },
            {
                "skill_id": "D2", "skill_kind": "DECISION_PROGRAM",
                "schema_match_score": 0.8, "retrieval_rank": 1,
                "primitive_type": "package_shape", "visual_operation": ["compare"],
                "intermediate_concept": "SOIC",
            },
        ]
        payload = {"gate_results": [
            {
                "skill_id": card["skill_id"], "gate_decision": "REJECT",
                "failure_boundary_status": "UNKNOWN", "question_relevance": "yes",
                "required_evidence_present": "partial", "option_mapping_possible": "yes",
                "visual_pattern_match": "partial", "matched_visual_fields": ["pin_count"],
            }
            for card in cards
        ]}
        expected_audits = frozen_parse_skill_gate_audits(deepcopy(payload), deepcopy(cards))
        actual_audits = self.policy.parse_skill_gate_audits(deepcopy(payload), deepcopy(cards))
        expected_selected = frozen_select_skills_with_forced(expected_audits, limit=3)
        actual_selected = self.policy.select_skills_with_forced(actual_audits, limit=3)
        self.assertEqual(actual_selected, expected_selected)
        self.assertEqual(actual_selected[0].admission_mode, AdmissionMode.FORCED)
        signature = {"pin_count": 8, "unknown": "unknown"}
        self.assertEqual(
            self.policy.prepare_admitted_skill_cards(cards, actual_selected, signature),
            frozen_prepare_admitted_skill_cards(cards, expected_selected, signature),
        )

    def test_admit_conforms_to_protocol_and_ranks_generic_experiences(self):
        self.assertIsInstance(self.policy, AdmissionPolicy)
        capabilities = TaskCapabilities(
            modalities=(), answer_mode=AnswerMode.MULTIPLE_CHOICE,
        )
        options = (AnswerOption("A", "DIP"), AnswerOption("B", "SOIC"))
        query = InferenceInput(
            sample_id="query", task="task2", question="Identify the DIP package",
            capabilities=capabilities, options=options,
            metadata={"visual_signature": {"pin_layout": "dual inline"}},
        )
        close_problem = InferenceInput(
            sample_id="close", task="task2", question="Identify the DIP package",
            capabilities=capabilities, options=options,
            metadata={"visual_signature": {"pin_layout": "dual inline"}},
        )
        distant_problem = InferenceInput(
            sample_id="distant", task="task2", question="routing traces",
            capabilities=capabilities, options=(AnswerOption("A", "zigzag"),),
            metadata={"visual_signature": {"route": "zigzag"}},
        )
        experiences = [
            ExperienceRecord("distant", distant_problem, AnswerValue.for_option(distant_problem.options[0])),
            ExperienceRecord("close", close_problem, AnswerValue.for_option(close_problem.options[0])),
        ]
        admitted = self.policy.admit(query, experiences)
        self.assertEqual([row.experience.experience_id for row in admitted], ["close", "distant"])
        self.assertEqual(admitted[0].score, 1.0)
        self.assertEqual([criterion.name for criterion in admitted[0].criteria], [
            "visual_similarity", "intent_similarity", "option_similarity",
        ])


if __name__ == "__main__":
    unittest.main()
