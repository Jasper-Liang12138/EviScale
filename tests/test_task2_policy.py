import unittest
from copy import deepcopy
from types import SimpleNamespace

from pcb_aha.adapters.task2 import Task2Adapter
from pcb_aha.contracts import (
    BundleStatus,
    ClauseLogic,
    ClauseStatus,
    FailureBoundaryStatus,
    GateDecision,
    QueryPolarity,
)
from pcb_aha.adapters.task2.admission import Task2AdmissionPolicy
from pcb_aha.adapters.task2.semantics import Task2SemanticsPolicy
from pcb_aha.stages.evidence_adjudication import build_answer_bundles


_FROZEN_ADMISSION = Task2AdmissionPolicy()
_FROZEN_SEMANTICS = Task2SemanticsPolicy()
frozen_filter_visual_case = _FROZEN_ADMISSION.filter_visual_case
frozen_infer_question_intent = _FROZEN_ADMISSION.infer_question_intent
frozen_retrieve_skill_cards = _FROZEN_ADMISSION.retrieve_skill_cards
frozen_retrieve_visual_case = _FROZEN_ADMISSION.retrieve_visual_case
frozen_select_skills_with_forced = _FROZEN_ADMISSION.select_skills_with_forced
frozen_parse_program_option_clauses = _FROZEN_SEMANTICS.parse_program_option_clauses


def frozen_build_answer_bundles(proposed, clauses, alignments, *, semantics):
    bundles = build_answer_bundles(set(proposed) - {"E"}, clauses, alignments, semantics=semantics)
    if "E" in proposed:
        bundles["E"] = _FROZEN_SEMANTICS.evaluate_e_gate(
            set(proposed), clauses, alignments, query_mode=semantics.polarity
        )
    return bundles


class Task2PolicyCharacterizationTests(unittest.TestCase):
    def setUp(self):
        self.adapter = Task2Adapter()
        self.admission = self.adapter.admission_policy
        self.semantics = self.adapter.semantics_policy

    def test_five_intents_match_frozen_behavior(self):
        cases = [
            ("Which routing pattern is shown?", [], "routing"),
            ("What is this component used for?", [], "application_function"),
            ("Which category does it belong to?", [], "component_family"),
            ("Which component is left of the IC?", [], "relational_structure"),
            ("Identify the package.", [], "package_recognition"),
        ]
        for question, options, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(
                    self.admission.infer_question_intent(question, options),
                    frozen_infer_question_intent(question, options),
                )
                self.assertEqual(expected, self.admission.infer_question_intent(question, options))

    def test_raw_retrieval_matches_frozen_weighting_and_stable_first_tie(self):
        current = SimpleNamespace(
            sample_id="q", image_path="q.png", question="package", options=[["A", "DIP"]]
        )
        first = SimpleNamespace(
            sample_id="first", image_path="1.png", question="package", options=[["A", "DIP"]], answer="A"
        )
        second = SimpleNamespace(
            sample_id="second", image_path="2.png", question="package", options=[["A", "DIP"]], answer="B"
        )
        signatures = {
            "q": {"pin_layout": "dual inline"},
            "first": {"pin_layout": "dual inline"},
            "second": {"pin_layout": "dual inline"},
        }

        old = frozen_retrieve_visual_case(current, [first, second], signatures)
        new = self.admission.retrieve_visual_case(current, [first, second], signatures)

        self.assertEqual(new, old)
        self.assertEqual(new[0].sample_id, "first")
        self.assertAlmostEqual(new[1]["retrieval"]["score"], 1.0)

    def test_skill_retrieval_matches_frozen_formulas_ties_quotas_and_shape(self):
        skills = []
        for index in range(1, 5):
            skills.append({
                "skill_id": f"D{index}",
                "metadata": {
                    "skill_kind": "DECISION_PROGRAM",
                    "question_intent": "package_recognition",
                    "visual_pattern": {"pin_layout": "dual inline"},
                    "intermediate_concept": f"decision-{index}",
                },
                "validation": {"heldout_samples": 10 - index},
            })
            skills.append({
                "skill_id": f"P{index}",
                "metadata": {
                    "skill_kind": "VISUAL_PRIMITIVE",
                    "question_intent": "package_recognition",
                    "visual_pattern": {"pin_layout": "dual inline"},
                    "intermediate_concept": f"primitive-{index}",
                },
                "validation": {"heldout_samples": 10 - index},
            })
        bank = {"skills": skills}
        signature = {"pin_layout": "dual inline"}

        old = frozen_retrieve_skill_cards(
            bank, signature, top_k=6, question="Identify package", options=[["A", "DIP"]]
        )
        new = self.admission.retrieve_skill_cards(
            bank, signature, top_k=6, question="Identify package", options=[["A", "DIP"]]
        )

        self.assertEqual(new, old)
        self.assertEqual([row["skill_id"] for row in new], ["D1", "D2", "D3", "P1", "P2", "P3"])
        self.assertEqual(
            set(new[0]),
            {
                "skill_id", "schema_match_score", "retrieval_score", "retrieval_rank",
                "intent_match_score", "option_match_score", "skill_kind", "question_intent",
                "primitive_type", "visual_pattern", "input_requirements", "visual_operation",
                "intermediate_concept", "option_conditioned", "option_semantics",
                "hard_negative_boundaries", "option_mapping_schema",
            },
        )

    def test_transfer_filtering_matches_frozen_behavior(self):
        case = {
            "sample_id": "old", "image_path": "old.png", "question": "old question",
            "options": [["A", "DIP"]], "answer": "A",
            "visual_signature": {"pin_count": "8"},
        }
        audit = {
            "same_question_intent": "partial", "same_visual_pattern": "yes",
            "same_option_semantics": "no", "transfer_decision": "use",
        }
        self.assertEqual(
            self.admission.filter_visual_case(case, audit).__dict__,
            frozen_filter_visual_case(case, audit).__dict__,
        )

    def test_forced_skill_selection_matches_frozen_behavior(self):
        cards = [
            {
                "skill_id": "D1", "skill_kind": "DECISION_PROGRAM",
                "schema_match_score": 0.6, "retrieval_rank": 2,
            },
            {
                "skill_id": "D2", "skill_kind": "DECISION_PROGRAM",
                "schema_match_score": 0.8, "retrieval_rank": 1,
            },
        ]
        payload = {"gate_results": [
            {
                "skill_id": card["skill_id"], "gate_decision": "REJECT",
                "failure_boundary_status": "UNKNOWN", "question_relevance": "yes",
                "required_evidence_present": "partial", "option_mapping_possible": "yes",
                "visual_pattern_match": "partial",
            }
            for card in cards
        ]}
        old_audits = self._old_audits(payload, cards)
        new_audits = self.admission.parse_skill_gate_audits(payload, cards)

        old = frozen_select_skills_with_forced(old_audits, limit=3)
        new = self.admission.select_skills_with_forced(new_audits, limit=3)

        self.assertEqual([row.skill_id for row in new], [row.skill_id for row in old])
        self.assertEqual(new[0].admission_mode.value, old[0].admission_mode.value)
        self.assertEqual(new[0].forced_score, old[0].forced_score)

    def _old_audits(self, payload, cards):
        parse_skill_gate_audits = self.admission.parse_skill_gate_audits
        return parse_skill_gate_audits(deepcopy(payload), deepcopy(cards))

    def test_clause_parser_and_diagnostics_match_frozen_behavior(self):
        options = {
            "A": "power management, sensor applications",
            "B": "left and right",
            "C": "dual inline and eight pins",
            "D": "SOIC",
        }
        old_diagnostics = []
        new_diagnostics = []
        old = frozen_parse_program_option_clauses(
            options, proposed_answers={"A", "B", "C", "D", "E"}, diagnostics=old_diagnostics
        )
        new = self.semantics.parse_program_option_clauses(
            options, proposed_answers={"A", "B", "C", "D", "E"}, diagnostics=new_diagnostics
        )

        self.assertEqual(new, old)
        self.assertEqual(new_diagnostics, old_diagnostics)
        self.assertEqual(new["A"][0].logic, ClauseLogic.OR_ALTERNATIVE)
        self.assertTrue(new_diagnostics[1].fallback_used)

    def test_e_gate_matches_frozen_select_true_and_false_behavior(self):
        clauses = self.semantics.parse_program_option_clauses(
            {answer: f"option {answer}" for answer in "ABCD"},
            proposed_answers=set("ABCDE"),
        )
        refuted = {
            answer: {rows[0].clause_id: {"status": ClauseStatus.REFUTES.value, "argument_ids": []}}
            for answer, rows in clauses.items()
        }
        supported = {
            answer: {rows[0].clause_id: {"status": ClauseStatus.SUPPORTS.value, "argument_ids": []}}
            for answer, rows in clauses.items()
        }
        for mode, alignments in (
            (QueryPolarity.SELECT_TRUE, refuted),
            (QueryPolarity.SELECT_FALSE, supported),
        ):
            old = frozen_build_answer_bundles(
                set("ABCDE"), clauses, alignments,
                semantics=self.semantics.question_semantics(mode, "test"),
            )
            new = self.semantics.evaluate_e_gate(
                set("ABCDE"), clauses, alignments, query_mode=mode,
            )
            self.assertEqual(new, old["E"])
            self.assertEqual(new.status, BundleStatus.FULL)
            self.assertTrue(new.special_rule_valid)


if __name__ == "__main__":
    unittest.main()
