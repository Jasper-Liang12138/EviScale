import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pcb_aha.contracts import (
    AdmissionMode, AnswerBundle, BundleStatus, CCEADecision, SourceHypothesis,
    DecisionStatus, EvidenceArgument, AHAResult,
)
from pcb_aha.reporting import append_result_trace, summarize_results


class ReportingTests(unittest.TestCase):
    def test_trace_writer_records_formal_forced_choice_contract(self):
        result = AHAResult(
            sample_id="x", gold_answer="C",
            hypotheses={"baseline": SourceHypothesis("baseline", "B"), "raw": SourceHypothesis("raw", "C")},
            decision=CCEADecision(
                status=DecisionStatus.RESOLVED_BY_FORCED_CHOICE,
                final_answer="C",
                evidence_status=DecisionStatus.UNRESOLVED,
                forced_choice_used=True,
                tied_answers=["B", "C"],
                diagnostics={"forced_choice": {"winner": "C", "observation": "triangular", "reason": "closer"}},
            ),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            append_result_trace(path, result)
            row = json.loads(path.read_text().strip())

        self.assertEqual(row["decision"]["status"], "RESOLVED_BY_FORCED_CHOICE")
        self.assertEqual(row["decision"]["evidence_status"], "UNRESOLVED")
        self.assertEqual(row["decision"]["final_answer"], "C")
        self.assertTrue(row["decision"]["forced_choice_used"])

    def test_reports_formal_ccea_oracle_and_forced_choice(self):
        result = AHAResult(
            sample_id="x", gold_answer="C",
            hypotheses={"baseline": SourceHypothesis("baseline", "B"), "raw": SourceHypothesis("raw", "C")},
            decision=CCEADecision(
                status=DecisionStatus.RESOLVED_BY_FORCED_CHOICE,
                final_answer="C",
                evidence_status=DecisionStatus.UNRESOLVED,
                forced_choice_used=True,
                tied_answers=["B", "C"],
                diagnostics={"forced_choice": {"winner": "C", "observation": "triangular", "reason": "closer"}},
            ),
        )

        report = summarize_results([result])

        self.assertEqual(report["ccea_accuracy"], 0.0)
        self.assertEqual(report["strict_answer_accuracy"], 1.0)
        self.assertEqual(report["candidate_oracle_accuracy"], 1.0)
        self.assertEqual(report["forced_choice_count"], 1)
        self.assertEqual(report["forced_choice_rate"], 1.0)
        self.assertEqual(report["forced_choice_accuracy"], 1.0)
        self.assertEqual(report["forced_choice_cases"][0]["sample_id"], "x")
        self.assertEqual(report["ccea_unresolved_rate"], 1.0)

    def test_reports_candidate_skill_bundle_and_v42_audit_metrics(self):
        normal = SourceHypothesis(
            "skill", "C", provenance={"skill_admission_mode": AdmissionMode.NORMAL.value}
        )
        forced = SourceHypothesis(
            "skill", "A",
            provenance={
                "skill_admission_mode": AdmissionMode.FORCED.value,
                "invalid_e_repair_used": True,
                "invalid_e_repair_failed": True,
                "unverified_e_candidate": True,
            },
        )
        results = [
            AHAResult(
                sample_id="one", gold_answer="C",
                hypotheses={
                    "baseline": SourceHypothesis("baseline", "B"),
                    "raw": SourceHypothesis("raw", "C"),
                    "skill": normal,
                },
                decision=CCEADecision(
                    DecisionStatus.RESOLVED_BY_EVIDENCE, "C",
                    DecisionStatus.RESOLVED_BY_EVIDENCE,
                ),
                admission={"raw_transfer_used": True},
                adjudication={
                    "query_mode": "SELECT_TRUE",
                    "final_alignment": {"arguments": [EvidenceArgument("ARG1", ["AO1"], "layout", "C", "C_CL1")]},
                    "bundles": {"C": AnswerBundle("C", BundleStatus.FULL, argument_ids=["ARG1"])},
                    "clause_diagnostics": [{"fallback_used": True}],
                    "diagnostics": {
                        "alignment_audit_used": True,
                        "alignment_audit_changed": True,
                        "alignment_audit_parse_failure_count": 0,
                        "primary_alignment_parse_failure_count": 0,
                    },
                },
            ),
            AHAResult(
                sample_id="two", gold_answer="A",
                hypotheses={
                    "baseline": SourceHypothesis("baseline", "A"),
                    "raw": SourceHypothesis("raw", "A"),
                    "skill": forced,
                },
                decision=CCEADecision(
                    DecisionStatus.RESOLVED_BY_EVIDENCE, "A",
                    DecisionStatus.RESOLVED_BY_EVIDENCE,
                ),
                admission={"raw_transfer_used": False},
                adjudication={
                    "query_mode": "SELECT_FALSE",
                    "final_alignment": {"arguments": []},
                    "bundles": {"A": AnswerBundle("A", BundleStatus.PARTIAL)},
                    "diagnostics": {
                        "alignment_audit_used": False,
                        "alignment_audit_changed": False,
                        "alignment_audit_parse_failure_count": 0,
                        "primary_alignment_parse_failure_count": 0,
                    },
                },
            ),
        ]

        report = summarize_results(results)

        self.assertEqual(report["candidate_disagreement_rate"], 0.5)
        self.assertEqual(report["alignment_audit_count"], 1)
        self.assertEqual(report["alignment_audit_rate"], 0.5)
        self.assertEqual(report["alignment_audit_changed_count"], 1)
        self.assertEqual(report["query_mode_select_true_count"], 1)
        self.assertEqual(report["query_mode_select_false_count"], 1)
        self.assertEqual(report["normal_admission_rate"], 0.5)
        self.assertEqual(report["forced_admission_rate"], 0.5)
        self.assertEqual(report["invalid_e_repair_count"], 1)
        self.assertEqual(report["clause_parser_fallback_count"], 1)
        self.assertEqual(report["bundle_status_counts"], {"FULL": 1, "PARTIAL": 1, "INVALID": 0})
        self.assertEqual(report["infrastructure_failure_count"], 0)
        self.assertNotIn("alignment_conflict_count", report)
        self.assertNotIn("strict_review_count", report)


if __name__ == "__main__":
    unittest.main()
