import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "aha" / "validate_retry_after_audit.py"
SPEC = importlib.util.spec_from_file_location("retry_validation", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class RetryValidationTests(unittest.TestCase):
    def test_pilot_acceptance_uses_fixed_original_invalid_subset(self):
        invalid = sorted(MODULE.ORIGINAL_INVALID_SUFFIXES)
        controls = [f"en-{300 + index}" for index in range(11)]
        results = []
        for index, suffix in enumerate(invalid + controls):
            gold = "B"
            final = "B" if suffix in invalid[:3] else "A"
            results.append({
                "sample_id": f"task2-example-{suffix}",
                "gold_answer": gold,
                "decision": {"final_answer": final},
                "adjudication": {
                    "bundles": {"B": {"status": "FULL"}},
                    "audit_rounds": [{"round_index": 1}, {"round_index": 2}]
                    if suffix in invalid[:5] else [{"round_index": 1}],
                },
            })
        report = {
            "total": 21,
            "non_empty_final_answer_count": 21,
            "infrastructure_failure_count": 0,
            "masked_answer_recurrence_count": 0,
            "results": results,
        }

        validation = MODULE.validate_pilot(report)

        self.assertTrue(validation["passed"])
        self.assertEqual(validation["original_invalid_recovered"], 5)
        self.assertEqual(validation["original_invalid_correct"], 3)

    def test_eval_requires_strict_non_regression_and_oracle_gain(self):
        report = {
            "total": 100,
            "non_empty_final_answer_count": 100,
            "infrastructure_failure_count": 0,
            "masked_answer_recurrence_count": 0,
            "strict_answer_accuracy": 0.75,
            "candidate_oracle_accuracy": 0.81,
        }
        source = {
            "strict_answer_accuracy": 0.74,
            "candidate_oracle_accuracy": 0.79,
        }

        validation = MODULE.validate_eval(report, source)

        self.assertTrue(validation["passed"])


if __name__ == "__main__":
    unittest.main()
