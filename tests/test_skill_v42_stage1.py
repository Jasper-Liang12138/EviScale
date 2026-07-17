import unittest

from pcb_aha.adapters.task2 import legacy_prompts as prompts
from pcb_aha.contracts import (
    AdmissionMode,
    FailureBoundaryStatus,
    GateDecision,
)
from pcb_aha.adapters.task2.contracts import SkillAdmissionAudit, SkillKind
from skill_builders.task2.v42.builder import (
    deduplicate_skill_cards,
    infer_question_intent,
)
from pcb_aha.adapters.task2.admission import Task2AdmissionPolicy


_ADMISSION = Task2AdmissionPolicy()
retrieve_skill_cards = _ADMISSION.retrieve_skill_cards
select_skills_with_forced = _ADMISSION.select_skills_with_forced


def _skill(skill_id, kind, intent, operation, concept, visual=None):
    return {
        "skill_id": skill_id,
        "metadata": {
            "skill_kind": kind,
            "question_intent": intent,
            "visual_operation": operation,
            "intermediate_concept": concept,
            "visual_pattern": visual or {"pin_layout": "vertical"},
            "validation": {"heldout_samples": 8},
        },
        "validation": {"heldout_samples": 8, "skill_answer_accuracy": 0.7},
    }


class SkillV42Stage1Tests(unittest.TestCase):
    def test_intent_parser_uses_option_semantics_for_relational_questions(self):
        intent = infer_question_intent(
            "A notable feature of the component package is",
            [
                ["A", "left and right pins are symmetrical"],
                ["B", "upper and lower pads share the same number"],
                ["C", "all pins are on one side"],
                ["D", "the body is circular"],
            ],
        )

        self.assertEqual(intent, "relational_structure")
        self.assertEqual(
            infer_question_intent("Which category does this package belong to?", []),
            "component_family",
        )
        self.assertEqual(
            infer_question_intent("What is this component used for?", []),
            "application_function",
        )

    def test_bank_deduplication_removes_duplicate_ids_procedures_and_concepts(self):
        rows = [
            _skill("same", "DECISION_PROGRAM", "component_family", "compare all options", "family match"),
            _skill("same", "DECISION_PROGRAM", "component_family", "better procedure", "better concept"),
            _skill("other", "DECISION_PROGRAM", "component_family", "better procedure", "new concept"),
            _skill("third", "DECISION_PROGRAM", "component_family", "unique procedure", "better concept"),
        ]
        rows[1]["validation"]["heldout_samples"] = 12

        deduplicated = deduplicate_skill_cards(rows)

        self.assertEqual([row["skill_id"] for row in deduplicated], ["same"])
        self.assertEqual(deduplicated[0]["metadata"]["visual_operation"], "better procedure")

    def test_retrieval_returns_three_decisions_and_three_primitives_without_duplicates(self):
        decisions = [
            _skill(f"d{index}", "DECISION_PROGRAM", "component_family", f"decision {index}", f"concept {index}")
            for index in range(4)
        ]
        primitives = [
            _skill(f"p{index}", "VISUAL_PRIMITIVE", "component_family", f"primitive {index}", f"field {index}")
            for index in range(4)
        ]
        bank = {"skills": decisions + [decisions[0]] + primitives}

        retrieved = retrieve_skill_cards(
            bank,
            {"pin_layout": "vertical"},
            top_k=6,
            question="Which component family is shown?",
            options=[["A", "SOIC"], ["B", "TO-92"]],
        )

        self.assertEqual(len(retrieved), 6)
        self.assertEqual(len({row["skill_id"] for row in retrieved}), 6)
        self.assertEqual(sum(row["skill_kind"] == "DECISION_PROGRAM" for row in retrieved), 3)
        self.assertEqual(sum(row["skill_kind"] == "VISUAL_PRIMITIVE" for row in retrieved), 3)
        self.assertTrue(all("option_semantics" in row for row in retrieved if row["skill_kind"] == "DECISION_PROGRAM"))

    def test_normal_admission_selects_one_decision_and_at_most_two_primitives(self):
        audits = [
            SkillAdmissionAudit(
                "d1", GateDecision.APPLICABLE, FailureBoundaryStatus.CLEAR,
                ["package_shape"], "yes", "yes", 0.9,
                skill_kind=SkillKind.DECISION_PROGRAM,
            ),
            SkillAdmissionAudit(
                "d2", GateDecision.APPLICABLE, FailureBoundaryStatus.CLEAR,
                ["pin_count"], "yes", "yes", 0.8,
                skill_kind=SkillKind.DECISION_PROGRAM,
            ),
            SkillAdmissionAudit(
                "p1", GateDecision.APPLICABLE, FailureBoundaryStatus.CLEAR,
                ["pin_count"], "yes", "yes", 0.9,
                skill_kind=SkillKind.VISUAL_PRIMITIVE,
            ),
            SkillAdmissionAudit(
                "p2", GateDecision.UNCERTAIN, FailureBoundaryStatus.CLEAR,
                ["package_shape"], "yes", "yes", 0.7,
                skill_kind=SkillKind.VISUAL_PRIMITIVE,
            ),
            SkillAdmissionAudit(
                "p3", GateDecision.APPLICABLE, FailureBoundaryStatus.CLEAR,
                ["orientation"], "yes", "yes", 0.6,
                skill_kind=SkillKind.VISUAL_PRIMITIVE,
            ),
        ]

        selected = select_skills_with_forced(audits, limit=3)

        self.assertEqual(sum(row.skill_kind is SkillKind.DECISION_PROGRAM for row in selected), 1)
        self.assertLessEqual(sum(row.skill_kind is SkillKind.VISUAL_PRIMITIVE for row in selected), 2)
        self.assertTrue(all(row.admission_mode is AdmissionMode.NORMAL for row in selected))

    def test_forced_admission_never_selects_a_primitive(self):
        audits = [
            SkillAdmissionAudit(
                "p1", GateDecision.REJECT, FailureBoundaryStatus.TRIGGERED,
                ["pin_count"], "yes", "yes", 1.0,
                skill_kind=SkillKind.VISUAL_PRIMITIVE,
            ),
            SkillAdmissionAudit(
                "d1", GateDecision.REJECT, FailureBoundaryStatus.TRIGGERED,
                ["package_shape"], "partial", "partial", 0.2,
                skill_kind=SkillKind.DECISION_PROGRAM,
            ),
        ]

        selected = select_skills_with_forced(audits, limit=3)

        self.assertEqual([row.skill_id for row in selected], ["d1"])
        self.assertEqual(selected[0].admission_mode, AdmissionMode.FORCED)

    def test_forced_decision_keeps_normally_admitted_primitives(self):
        audits = [
            SkillAdmissionAudit(
                "d1", GateDecision.REJECT, FailureBoundaryStatus.TRIGGERED,
                ["package_shape"], "partial", "partial", 0.2,
                skill_kind=SkillKind.DECISION_PROGRAM,
            ),
            SkillAdmissionAudit(
                "p1", GateDecision.APPLICABLE, FailureBoundaryStatus.CLEAR,
                ["pin_count"], "yes", "yes", 0.9,
                skill_kind=SkillKind.VISUAL_PRIMITIVE,
            ),
        ]

        selected = select_skills_with_forced(audits, limit=3)

        self.assertEqual([row.skill_id for row in selected], ["d1", "p1"])
        self.assertEqual(selected[0].admission_mode, AdmissionMode.FORCED)
        self.assertEqual(selected[1].admission_mode, AdmissionMode.NORMAL)

    def test_inference_signature_has_relational_fields_without_training_targets(self):
        prompt = prompts.visual_signature("Which package?", [["A", "SOIC"], ["B", "DIP"]])

        self.assertIn('"relational_structure"', prompt)
        self.assertIn('"routing_pattern"', prompt)
        self.assertNotIn('"target_concept"', prompt)
        self.assertNotIn('"target_application"', prompt)
        self.assertNotIn("correct option", prompt.lower())


if __name__ == "__main__":
    unittest.main()
