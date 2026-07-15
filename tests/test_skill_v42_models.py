import unittest

from pcb_aha import contracts as models


class SkillV42ModelTests(unittest.TestCase):
    def test_skill_kind_has_decision_and_primitive_values(self):
        skill_kind = getattr(models, "SkillKind", None)

        self.assertIsNotNone(skill_kind)
        self.assertEqual(skill_kind.DECISION_PROGRAM.value, "DECISION_PROGRAM")
        self.assertEqual(skill_kind.VISUAL_PRIMITIVE.value, "VISUAL_PRIMITIVE")

    def test_candidate_parses_structured_skill_uses(self):
        card = models.SourceHypothesis.from_payload(
            "skill",
            {
                "answer": "C",
                "skill_ids": ["decision-component-family"],
                "skill_uses": [
                    {
                        "skill_id": "decision-component-family",
                        "observed_fields": ["pin_count", "package_shape"],
                        "operation_result": "three pins in a D-shaped body",
                        "intermediate_concept": "three-pin through-hole package",
                        "mapped_option": "C",
                    }
                ],
            },
        )

        self.assertEqual(len(card.skill_uses), 1)
        self.assertEqual(card.skill_uses[0].skill_id, "decision-component-family")
        self.assertEqual(card.skill_uses[0].mapped_option, "C")


if __name__ == "__main__":
    unittest.main()
