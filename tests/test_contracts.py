import unittest

from eviscale.contracts import (
    AnswerOption, AnswerValue, BundleStatus, SourceHypothesis, DecisionStatus, FailureBoundaryStatus,
    GateDecision, QueryPolarity, TransferMatch,
)


class ModelTests(unittest.TestCase):
    def test_candidate_locks_legal_answer(self):
        answer = AnswerValue.for_option(AnswerOption("B", "beta"))
        card = SourceHypothesis.from_payload(
            "baseline", {"locked_answer": answer.to_dict(), "observations": []}
        )
        self.assertEqual(card.locked_answer, answer)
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
