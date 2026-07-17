import unittest

from pcb_aha.contracts import (
    AnswerOption,
    AnswerValue,
    CCEADecision,
    SourceHypothesis,
    DecisionStatus,
    AHAResult,
)
from pcb_aha.adapters.task2 import Task2Adapter
from pcb_aha.reporting import summarize_results


def _result(sample_id, gold, baseline, raw, skill, intent, retrieved, admitted):
    options = {
        answer: AnswerOption(answer, answer.lower()) for answer in "ABCDE"
    }
    value = lambda answer: AnswerValue.for_option(options[answer])
    return AHAResult(
        sample_id=sample_id,
        gold_answer=value(gold),
        hypotheses={
            "baseline": SourceHypothesis("baseline", value(baseline)),
            "raw": SourceHypothesis("raw", value(raw)),
            "skill": SourceHypothesis("skill", value(skill)),
        },
        decision=CCEADecision(
            DecisionStatus.RESOLVED_BY_EVIDENCE,
            skill,
            DecisionStatus.RESOLVED_BY_EVIDENCE,
        ),
        admission={
            "question_intent": intent,
            "retrieved_skill_types": retrieved,
            "admitted_skill_types": admitted,
            "duplicate_skill_id_count": 0,
        },
    )


class SkillV42ReportingTests(unittest.TestCase):
    def test_reports_skill_marginal_oracle_and_type_metrics(self):
        rows = [
            _result(
                "rescue", "C", "A", "B", "C", "component_family",
                ["DECISION_PROGRAM", "VISUAL_PRIMITIVE"],
                ["DECISION_PROGRAM", "VISUAL_PRIMITIVE"],
            ),
            _result(
                "agreement", "A", "A", "A", "A", "package_recognition",
                ["DECISION_PROGRAM", "VISUAL_PRIMITIVE"],
                ["DECISION_PROGRAM"],
            ),
            _result(
                "miss", "D", "B", "C", "A", "routing",
                ["DECISION_PROGRAM", "VISUAL_PRIMITIVE"],
                ["VISUAL_PRIMITIVE"],
            ),
        ]

        report = summarize_results(rows, adapter=Task2Adapter())["task_metrics"]

        self.assertAlmostEqual(report["baseline_raw_oracle"], 1 / 3)
        self.assertEqual(report["skill_unique_correct_count"], 1)
        self.assertAlmostEqual(report["skill_marginal_oracle_gain"], 1 / 3)
        self.assertAlmostEqual(report["skill_answer_agreement_with_baseline"], 1 / 3)
        self.assertAlmostEqual(report["skill_answer_agreement_with_raw"], 1 / 3)
        self.assertAlmostEqual(report["decision_skill_activation_rate"], 2 / 3)
        self.assertEqual(report["primitive_only_admission_count"], 1)
        self.assertEqual(report["skill_e_count"], 0)
        self.assertEqual(report["all_e_candidate_count"], 0)
        self.assertEqual(report["duplicate_skill_id_count"], 0)
        self.assertIn("routing", report["intent_to_skill_coverage"])
        self.assertEqual(report["oracle_miss_cases"][0]["sample_id"], "miss")


if __name__ == "__main__":
    unittest.main()
