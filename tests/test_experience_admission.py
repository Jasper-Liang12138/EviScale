import unittest

from pcb_aha.contracts import AdmissionMode, FailureBoundaryStatus, GateDecision, TransferMatch
from pcb_aha.adapters.task2.contracts import SkillAdmissionAudit
from pcb_aha.adapters.task2.admission import Task2AdmissionPolicy


_POLICY = Task2AdmissionPolicy()
filter_visual_case = _POLICY.filter_visual_case
prepare_admitted_skill_cards = _POLICY.prepare_admitted_skill_cards
select_diverse_skills = _POLICY.select_diverse_skills
select_skills_with_forced = _POLICY.select_skills_with_forced


class Stage1Tests(unittest.TestCase):
    def test_raw_fallback_removes_historical_answer(self):
        case = {"sample_id":"x", "question":"old", "options":{"A":"x"}, "answer":"A", "image_path":"x.png"}
        audit = {"same_question_intent":"no", "same_visual_pattern":"yes", "same_option_semantics":"no", "transfer_decision":"use"}
        filtered = filter_visual_case(case, audit)
        self.assertFalse(filtered.raw_transfer_used)
        self.assertIsNone(filtered.historical_answer)

    def test_triggered_failure_boundary_is_never_admitted(self):
        audits = [
            SkillAdmissionAudit("bad", GateDecision.UNCERTAIN, FailureBoundaryStatus.TRIGGERED, ["pin_layout"], "yes", "yes", 0.9),
            SkillAdmissionAudit("good", GateDecision.APPLICABLE, FailureBoundaryStatus.CLEAR, ["package_form"], "yes", "yes", 0.5),
        ]
        selected = select_diverse_skills(audits, limit=3)
        self.assertEqual([row.skill_id for row in selected], ["good"])
        self.assertEqual(selected[0].admission_mode, AdmissionMode.NORMAL)

    def test_all_rejected_forces_exactly_one_by_audit_score(self):
        audits = [
            SkillAdmissionAudit(
                "visual-high", GateDecision.REJECT, FailureBoundaryStatus.TRIGGERED,
                ["pin_layout"], "yes", "partial", 0.9,
                option_mapping_possible="no", visual_pattern_match="yes",
                violated_failure_boundaries=["pin count mismatch"], retrieval_rank=1,
            ),
            SkillAdmissionAudit(
                "question-fit", GateDecision.REJECT, FailureBoundaryStatus.TRIGGERED,
                ["orientation"], "yes", "yes", 0.4,
                option_mapping_possible="yes", visual_pattern_match="partial",
                violated_failure_boundaries=["package shape mismatch"], retrieval_rank=2,
            ),
        ]

        selected = select_skills_with_forced(audits, limit=3)

        self.assertEqual([row.skill_id for row in selected], ["question-fit"])
        self.assertEqual(selected[0].gate_decision, GateDecision.REJECT)
        self.assertEqual(selected[0].admission_mode, AdmissionMode.FORCED)
        self.assertEqual(selected[0].forced_reason, "no_normally_admissible_skill")

    def test_forced_card_contains_only_matched_current_fields_and_procedure(self):
        audit = SkillAdmissionAudit(
            "s1", GateDecision.REJECT, FailureBoundaryStatus.TRIGGERED,
            ["pin_layout"], "yes", "partial", 0.8,
            option_mapping_possible="partial", visual_pattern_match="partial",
            missing_required_fields=["package_shape"],
            violated_failure_boundaries=["shape mismatch"],
            admission_mode=AdmissionMode.FORCED,
        )
        retrieved = [{
            "skill_id": "s1",
            "visual_pattern": {"invariant": "three-pin TO package"},
            "visual_operation": ["inspect pin layout"],
            "intermediate_concept": "three-pin package",
            "option_mapping_schema": "map directly to TO-92",
        }]

        cards = prepare_admitted_skill_cards(
            retrieved, [audit], {"pin_layout": "vertical", "package_shape": "round"}
        )

        self.assertEqual(cards[0]["admission_mode"], "FORCED")
        self.assertEqual(cards[0]["matched_visual_pattern"], {"pin_layout": "vertical"})
        self.assertNotIn("visual_pattern", cards[0])
        self.assertNotIn("option_mapping_schema", cards[0])

    def test_forced_identity_skill_does_not_expose_identity_concept(self):
        audit = SkillAdmissionAudit(
            "identity", GateDecision.REJECT, FailureBoundaryStatus.TRIGGERED,
            ["pin_layout"], "yes", "partial", 0.7,
            admission_mode=AdmissionMode.FORCED,
        )
        cards = prepare_admitted_skill_cards(
            [{
                "skill_id":"identity", "primitive_type":"component_identity",
                "visual_operation":["inspect visible package fields"],
                "intermediate_concept":"TO-92",
            }],
            [audit], {"pin_layout":"vertical"},
        )

        self.assertEqual(cards[0]["intermediate_concept"], "")
