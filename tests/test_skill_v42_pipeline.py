import unittest

from eviscale.adapters.task2.evidence import Task2EvidencePolicy


class SkillV42PipelineTests(unittest.TestCase):
    def test_inference_signature_requires_relational_and_routing_fields(self):
        fields = Task2EvidencePolicy.signature_fields
        self.assertIn("relational_structure", fields)
        self.assertIn("routing_pattern", fields)
        self.assertNotIn("target_concept", fields)
        self.assertNotIn("target_application", fields)


if __name__ == "__main__":
    unittest.main()
