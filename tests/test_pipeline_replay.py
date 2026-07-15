import unittest
from types import SimpleNamespace

from pcb_aha.config import AHAConfig
from pcb_aha.contracts import SourceHypothesis, DecisionStatus, QueryPolarity
from pcb_aha.pipeline import (
    _run_adjudication, attach_llm_call_stats, attach_report_metadata,
    has_candidate_disagreement, select_evaluation_samples,
)
from pcb_aha.vlm_client import JsonResponseError


class ReplayTests(unittest.TestCase):
    class FakeClient:
        def __init__(self, payloads, fail_calls=None):
            self.payloads = iter(payloads)
            self.calls = 0
            self.fail_calls = set(fail_calls or [])

        def json(self, **kwargs):
            self.calls += 1
            if self.calls in self.fail_calls:
                raise JsonResponseError(f"call {self.calls} failed")
            return SimpleNamespace(
                payload=next(self.payloads), retried=False, finish_reason="stop"
            )

    def test_attaches_llm_stats_and_v42_metadata(self):
        report = {"total": 2}
        client = SimpleNamespace(
            call_stats=lambda: {"logical_calls": 14, "http_attempts": 15}
        )

        attach_report_metadata(
            attach_llm_call_stats(report, client), skill_bank_version="v4.1"
        )

        self.assertEqual(report["llm_calls"]["logical_calls"], 14)
        self.assertEqual(report["ccea_version"], "v4.2")
        self.assertEqual(report["skill_bank_version"], "v4.1")

    def test_selects_combined_val_and_test_in_manifest_order(self):
        def sample(split, sample_id):
            return SimpleNamespace(
                split=split, sample_id=sample_id,
                task="task2", question_type="choice",
            )

        samples = [
            sample("train", "train"), sample("val", "val-1"),
            sample("test", "test-1"), sample("val", "val-2"),
        ]

        selected = select_evaluation_samples(
            samples, splits=("val", "test"), limit=0
        )

        self.assertEqual(
            [sample.sample_id for sample in selected],
            ["val-1", "test-1", "val-2"],
        )

    def test_disagreement_depends_on_unique_non_empty_answers(self):
        self.assertFalse(has_candidate_disagreement({
            "baseline": SourceHypothesis("baseline", "C"),
            "raw": SourceHypothesis("raw", "C"),
            "skill": SourceHypothesis("skill", None),
        }))
        self.assertTrue(has_candidate_disagreement({
            "baseline": SourceHypothesis("baseline", "B"),
            "raw": SourceHypothesis("raw", "C"),
            "skill": SourceHypothesis("skill", "C"),
        }))

    def test_alignment_vlm_query_mode_drives_select_false(self):
        sample = SimpleNamespace(
            question="Which description is incorrect?",
            options=[("A", "Three pins"), ("D", "Numbering is reversed")],
            image_path="image.png",
        )
        cards = {
            source: SourceHypothesis(
                source, "D",
                observations=[{"text": "Numbers increase left to right", "dimension": "label"}],
            )
            for source in ("baseline", "raw", "skill")
        }
        client = self.FakeClient([
            {"verification": [{"id": "AO1", "status": "VERIFIED", "visible_evidence": "labels"}]},
            {
                "query_mode": "SELECT_FALSE",
                "query_mode_reason": "asks for the incorrect description",
                "arguments": [{"id": "A1", "observation_ids": ["AO1"], "dimension": "label", "answer": "D", "clause_id": "D_CL1"}],
                "alignments": {"D": {"D_CL1": {"status": "REFUTES", "argument_ids": ["A1"]}}},
            },
        ])

        decision, adjudication = _run_adjudication(client, sample, cards, AHAConfig())

        self.assertEqual(decision.final_answer, "D")
        self.assertEqual(adjudication["query_mode"], QueryPolarity.SELECT_FALSE)
        self.assertFalse(adjudication["diagnostics"]["alignment_audit_used"])

    def test_disagreement_audit_fully_replaces_primary_alignment(self):
        sample, cards = self._disputed_sample()
        client = self.FakeClient([
            self._verification(),
            self._alignment("B", audit_changed=False),
            self._alignment("C", audit_changed=True),
        ])

        decision, adjudication = _run_adjudication(client, sample, cards, AHAConfig())

        self.assertEqual(decision.final_answer, "C")
        self.assertEqual(
            [row.answer for row in adjudication["primary_alignment"]["arguments"]], ["B"]
        )
        self.assertEqual(
            [row.answer for row in adjudication["final_alignment"]["arguments"]], ["C"]
        )
        self.assertTrue(adjudication["diagnostics"]["alignment_audit_used"])
        self.assertTrue(adjudication["diagnostics"]["alignment_audit_changed"])

    def test_audit_failure_retains_primary_alignment(self):
        sample, cards = self._disputed_sample()
        client = self.FakeClient(
            [self._verification(), self._alignment("B", audit_changed=False)],
            fail_calls={3},
        )

        decision, adjudication = _run_adjudication(client, sample, cards, AHAConfig())

        self.assertEqual(decision.final_answer, "B")
        self.assertEqual(
            adjudication["primary_alignment"]["alignments"],
            adjudication["final_alignment"]["alignments"],
        )
        self.assertEqual(
            adjudication["diagnostics"]["alignment_audit_parse_failure_count"], 1
        )

    def test_audit_reason_only_change_is_not_counted_as_alignment_change(self):
        sample, cards = self._disputed_sample()
        primary = self._alignment("C", audit_changed=False)
        audited = self._alignment("C", audit_changed=True)
        audited["query_mode_reason"] = "same mode explained differently"
        client = self.FakeClient([self._verification(), primary, audited])

        _, adjudication = _run_adjudication(client, sample, cards, AHAConfig())

        self.assertFalse(adjudication["diagnostics"]["alignment_audit_changed"])

    def test_unresolved_tie_uses_forced_choice_as_formal_answer(self):
        sample, cards = self._disputed_sample()
        tied_alignment = {
            "query_mode": "SELECT_TRUE",
            "query_mode_reason": "ordinary identification",
            "audit_changed": False,
            "audit_reason": "",
            "arguments": [
                {"id": "A1", "observation_ids": ["AO1"], "dimension": "layout", "answer": "B", "clause_id": "B_CL1"},
                {"id": "A2", "observation_ids": ["AO1"], "dimension": "layout", "answer": "C", "clause_id": "C_CL1"},
            ],
            "alignments": {
                "B": {"B_CL1": {"status": "SUPPORTS", "argument_ids": ["A1"]}},
                "C": {"C_CL1": {"status": "SUPPORTS", "argument_ids": ["A2"]}},
            },
        }
        client = self.FakeClient([
            self._verification(), tied_alignment, tied_alignment,
            {"winner": None, "verification": {}, "observation": "unclear", "reason": "tie"},
            {"winner": "C", "observation": "closer triangular layout", "reason": "forced comparison"},
        ])

        decision, adjudication = _run_adjudication(client, sample, cards, AHAConfig())

        self.assertEqual(decision.status, DecisionStatus.RESOLVED_BY_FORCED_CHOICE)
        self.assertEqual(decision.evidence_status, DecisionStatus.UNRESOLVED)
        self.assertEqual(decision.final_answer, "C")
        self.assertTrue(decision.forced_choice_used)
        self.assertEqual(adjudication["forced_choice"]["winner"], "C")

    @staticmethod
    def _disputed_sample():
        sample = SimpleNamespace(
            question="Which layout is shown?",
            options=[("B", "Vertical"), ("C", "Triangular")],
            image_path="image.png",
        )
        cards = {
            "baseline": SourceHypothesis("baseline", "B", observations=[{"text": "Pins form a triangular layout", "dimension": "layout"}]),
            "raw": SourceHypothesis("raw", "C", observations=[{"text": "Pins form a triangular layout", "dimension": "layout"}]),
            "skill": SourceHypothesis("skill", "C", observations=[{"text": "Pins form a triangular layout", "dimension": "layout"}]),
        }
        return sample, cards

    @staticmethod
    def _verification():
        return {"verification": [{"id": "AO1", "status": "VERIFIED", "visible_evidence": "triangular"}]}

    @staticmethod
    def _alignment(winner, *, audit_changed):
        loser = "C" if winner == "B" else "B"
        return {
            "query_mode": "SELECT_TRUE",
            "query_mode_reason": "ordinary identification",
            "audit_changed": audit_changed,
            "audit_reason": "corrected visual entailment" if audit_changed else "",
            "arguments": [{"id": "A1", "observation_ids": ["AO1"], "dimension": "layout", "answer": winner, "clause_id": f"{winner}_CL1"}],
            "alignments": {
                winner: {f"{winner}_CL1": {"status": "SUPPORTS", "argument_ids": ["A1"]}},
                loser: {f"{loser}_CL1": {"status": "REFUTES", "argument_ids": ["A1"]}},
            },
        }


if __name__ == "__main__":
    unittest.main()
