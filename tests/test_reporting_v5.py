import unittest

from pcb_aha.contracts import (
    AHAResult,
    AnswerOption,
    AnswerValue,
    CCEADecision,
    DecisionStatus,
    SourceHypothesis,
)
from pcb_aha.reporting import summarize_results


class ReportingTests(unittest.TestCase):
    def test_generic_report_tracks_sources_oracle_forced_and_ccea(self):
        option_a = AnswerOption("A", "alpha")
        option_b = AnswerOption("B", "beta")
        gold = AnswerValue.for_option(option_b)
        result = AHAResult(
            sample_id="one",
            gold_answer=gold,
            hypotheses={
                "baseline": SourceHypothesis("baseline", AnswerValue.for_option(option_a)),
                "raw": SourceHypothesis("raw", gold),
                "skill": SourceHypothesis("skill", None, abstain=True),
            },
            decision=CCEADecision(
                DecisionStatus.RESOLVED_BY_FORCED_CHOICE,
                "B",
                DecisionStatus.UNRESOLVED,
                forced_choice_used=True,
            ),
        )
        report = summarize_results([result])
        self.assertEqual(report["candidate_oracle_accuracy"], 1.0)
        self.assertEqual(report["ccea_accuracy"], 1.0)
        self.assertEqual(report["forced_choice_count"], 1)
        self.assertEqual(report["source_hypothesis_metrics"]["raw"]["accuracy"], 1.0)

    def test_adapter_hook_adds_metrics_without_replacing_core_fields(self):
        class Adapter:
            def report_metrics(self, results):
                return {"task_metric": len(results)}

        report = summarize_results([], adapter=Adapter())
        self.assertEqual(report["total"], 0)
        self.assertEqual(report["task_metrics"], {"task_metric": 0})


if __name__ == "__main__":
    unittest.main()
