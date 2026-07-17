import json
import unittest

from pcb_aha.adapters.task2.contracts import SkillKind
from skill_builders.task2.v42.builder import (
    DecisionSkillMetrics,
    PrimitiveSkillMetrics,
    build_v42_bank_payload,
    compute_decision_metrics,
    decision_program_template,
    validate_decision_skill,
    validate_visual_primitive,
)


class SkillBankV42Tests(unittest.TestCase):
    def test_decision_validation_requires_unique_oracle_rescue(self):
        metrics = DecisionSkillMetrics(
            heldout_samples=8,
            skill_answer_accuracy=0.75,
            unique_rescue_count=0,
            incremental_oracle_gain=0.0,
            disagreement_precision=0.75,
            positive_applicability=0.8,
            negative_reject_rate=0.8,
        )

        result = validate_decision_skill(metrics)

        self.assertFalse(result.accepted)
        self.assertIn("no_unique_rescue", result.reasons)

    def test_decision_validation_accepts_complementary_skill(self):
        metrics = DecisionSkillMetrics(8, 0.75, 2, 0.25, 0.6, 0.8, 0.8)

        self.assertTrue(validate_decision_skill(metrics).accepted)

    def test_decision_validation_rejects_candidate_infrastructure_failure(self):
        metrics = DecisionSkillMetrics(8, 0.75, 2, 0.25, 0.6, 0.8, 0.8, 1)

        result = validate_decision_skill(metrics)

        self.assertFalse(result.accepted)
        self.assertIn("skill_candidate_infrastructure_failure", result.reasons)

    def test_primitive_validation_uses_stricter_v42_thresholds(self):
        passing = PrimitiveSkillMetrics(3, 2, 2, 0.75, 0.75)
        failing = PrimitiveSkillMetrics(3, 2, 2, 0.74, 0.75)

        self.assertTrue(validate_visual_primitive(passing).accepted)
        self.assertFalse(validate_visual_primitive(failing).accepted)

    def test_metrics_measure_unique_rescue_over_baseline_and_raw(self):
        records = [
            {"gold":"C", "skill":"C", "baseline":"A", "raw":"B", "applicable":True},
            {"gold":"A", "skill":"A", "baseline":"A", "raw":"B", "applicable":True},
            {"gold":"D", "skill":"B", "baseline":"C", "raw":"D", "applicable":True},
            {"gold":"B", "skill":"B", "baseline":"A", "raw":"A", "applicable":True},
            {"gold":"A", "skill":"A", "baseline":"B", "raw":"C", "applicable":True},
            {"gold":"C", "skill":"C", "baseline":"C", "raw":"C", "applicable":True},
        ]

        metrics = compute_decision_metrics(records, negative_reject_rate=0.8)

        self.assertEqual(metrics.unique_rescue_count, 3)
        self.assertAlmostEqual(metrics.incremental_oracle_gain, 0.5)
        self.assertAlmostEqual(metrics.skill_answer_accuracy, 5 / 6)

    def test_decision_program_is_option_conditioned_not_target_memorized(self):
        program = decision_program_template("component_family")
        serialized = str(program).lower()

        self.assertEqual(program["skill_kind"], SkillKind.DECISION_PROGRAM.value)
        self.assertTrue(program["option_conditioned"])
        self.assertIn("current option", serialized)
        self.assertNotIn("target_concept", serialized)
        self.assertNotIn("answer_letter", serialized)

    def test_bank_payload_keeps_all_accepted_cards_without_base_bank_merge(self):
        cards = [
            {"skill_id":f"d{index}", "metadata":{"visual_operation":f"op {index}", "intermediate_concept":f"c {index}"}}
            for index in range(12)
        ]
        cards[0]["metadata"]["target_concept"] = "gold package"
        cards[0]["metadata"]["target_application"] = "gold use"

        bank = build_v42_bank_payload(cards, rejected=[])

        self.assertEqual(bank["version"], "v4.2")
        self.assertEqual(len(bank["skills"]), 12)
        self.assertEqual(bank["build_summary"]["duplicate_skill_id_count"], 0)
        self.assertNotIn("target_concept", json.dumps(bank))
        self.assertNotIn("target_application", json.dumps(bank))


if __name__ == "__main__":
    unittest.main()
