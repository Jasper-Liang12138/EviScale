import unittest

from eviscale.contracts import (
    EviScaleResult,
    AnswerOption,
    AnswerValue,
    CCEADecision,
    DecisionStatus,
    SourceHypothesis,
)
from eviscale.reporting import summarize_results


class ReportingTests(unittest.TestCase):
    def test_generic_report_tracks_sources_oracle_forced_and_ccea(self):
        option_a = AnswerOption("A", "alpha")
        option_b = AnswerOption("B", "beta")
        gold = AnswerValue.for_option(option_b)
        result = EviScaleResult(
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
        self.assertEqual(
            report["source_hypothesis_metrics"]["raw"]["all_sample_accuracy"],
            1.0,
        )
        self.assertEqual(
            report["source_hypothesis_metrics"]["skill"]["all_sample_accuracy"],
            0.0,
        )
        self.assertEqual(report["candidate_disagreement_count"], 1)
        self.assertEqual(report["candidate_disagreement_rate"], 1.0)
        self.assertEqual(report["candidate_complementarity_count"], 1)
        self.assertEqual(report["candidate_complementarity_rate"], 1.0)

    def test_adapter_hook_adds_metrics_without_replacing_core_fields(self):
        class Adapter:
            def report_metrics(self, results):
                return {"task_metric": len(results)}

        report = summarize_results([], adapter=Adapter())
        self.assertEqual(report["total"], 0)
        self.assertEqual(report["task_metrics"], {"task_metric": 0})

    def test_report_aggregates_evidence_fusion_metrics(self):
        decision = CCEADecision(
            DecisionStatus.RESOLVED_BY_EVIDENCE,
            "A",
            DecisionStatus.RESOLVED_BY_EVIDENCE,
        )
        rows = [
            EviScaleResult(
                sample_id="one",
                gold_answer=None,
                hypotheses={},
                decision=decision,
                adjudication={"evidence_fusion_diagnostics": {
                    "proposal_count": 3,
                    "evidence_count": 2,
                    "group_count": 1,
                    "merged_proposal_count": 2,
                    "group_size_distribution": {"2": 1},
                    "cross_source_group_count": 1,
                    "fallback_used": False,
                    "vlm_skipped": False,
                }},
            ),
            EviScaleResult(
                sample_id="two",
                gold_answer=None,
                hypotheses={},
                decision=decision,
                adjudication={"evidence_fusion_diagnostics": {
                    "proposal_count": 2,
                    "evidence_count": 1,
                    "group_count": 1,
                    "merged_proposal_count": 2,
                    "group_size_distribution": {"2": 1},
                    "cross_source_group_count": 0,
                    "fallback_used": True,
                    "vlm_skipped": True,
                }},
            ),
        ]

        report = summarize_results(rows)

        self.assertEqual(report["evidence_fusion_proposal_count"], 5)
        self.assertEqual(report["evidence_fusion_count"], 3)
        self.assertEqual(report["evidence_fusion_reduction_rate"], 0.4)
        self.assertEqual(report["evidence_fusion_group_count"], 2)
        self.assertEqual(report["evidence_fusion_mean_group_size"], 2.0)
        self.assertEqual(report["evidence_fusion_group_size_distribution"], {"2": 2})
        self.assertEqual(report["evidence_fusion_cross_source_group_rate"], 0.5)
        self.assertEqual(report["evidence_fusion_fallback_count"], 1)
        self.assertEqual(report["evidence_fusion_vlm_skipped_count"], 1)


if __name__ == "__main__":
    unittest.main()
