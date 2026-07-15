import unittest

from pcb_aha.contracts import (
    BundleStatus, SourceHypothesis, DecisionStatus, FailureBoundaryStatus,
    GateDecision, QueryPolarity, TransferMatch,
)


class ModelTests(unittest.TestCase):
    def test_candidate_locks_legal_answer(self):
        card = SourceHypothesis.from_payload("baseline", {"final_answer": "b", "observations": []})
        self.assertEqual(card.locked_answer, "B")
        self.assertEqual(card.source, "baseline")

    def test_enums_have_unambiguous_values(self):
        self.assertEqual(TransferMatch.PARTIAL.value, "partial")
        self.assertEqual(GateDecision.REJECT.value, "REJECT")
        self.assertEqual(FailureBoundaryStatus.TRIGGERED.value, "TRIGGERED")
        self.assertEqual(BundleStatus.INVALID.value, "INVALID")
        self.assertEqual(DecisionStatus.UNRESOLVED.value, "UNRESOLVED")
        self.assertEqual(
            DecisionStatus.RESOLVED_BY_FORCED_CHOICE.value,
            "RESOLVED_BY_FORCED_CHOICE",
        )
        self.assertEqual(QueryPolarity.SELECT_FALSE.value, "SELECT_FALSE")
