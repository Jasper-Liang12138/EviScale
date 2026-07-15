import unittest
from types import SimpleNamespace

from pcb_aha.hypothesis_generation import enforce_skill_candidate, request_skill
from pcb_aha.contracts import (
    AdmissionMode, SourceHypothesis, FailureBoundaryStatus, GateDecision,
    SkillAdmissionAudit, SkillKind,
)


class CandidateTests(unittest.TestCase):
    def test_rejected_skill_reference_forces_abstain(self):
        card = SourceHypothesis.from_payload("skill", {"answer":"B", "skill_ids":["rejected"], "observations":[]})
        guarded = enforce_skill_candidate(card, admitted_skill_ids={"admitted"})
        self.assertIsNone(guarded.locked_answer)
        self.assertTrue(guarded.abstain)

    def test_skill_e_is_rejected_even_with_partial_ruleouts(self):
        card = SourceHypothesis.from_payload(
            "skill",
            {
                "answer": "E",
                "skill_uses": [{
                    "skill_id": "s1", "observed_fields": ["pin_count"],
                    "operation_result": "three pins", "intermediate_concept": "package",
                    "mapped_option": "E",
                }],
                "positive_ruleout_links": ["A"],
            },
        )
        guarded = enforce_skill_candidate(
            card, admitted_skill_ids={"s1"}, decision_skill_ids={"s1"},
        )
        self.assertIsNone(guarded.locked_answer)
        self.assertTrue(guarded.abstain)
        self.assertIn("skill_answer_must_be_a_to_d", guarded.diagnostics)

    def test_request_skill_repairs_invalid_e_to_non_e_answer(self):
        payloads = iter([
            {"answer":"E", "skill_uses":[], "observations":[], "claims":[]},
            {
                "answer":"B", "observations":[], "claims":[],
                "skill_uses":[{
                    "skill_id":"s1", "observed_fields":["pin_layout"],
                    "operation_result":"vertical pins", "intermediate_concept":"vertical package",
                    "mapped_option":"B",
                }],
            },
        ])

        class Client:
            def __init__(self):
                self.calls = 0

            def json(self, **kwargs):
                self.calls += 1
                return SimpleNamespace(payload=next(payloads))

        client = Client()
        sample = SimpleNamespace(question="Which package?", options=[("A", "x"), ("B", "y")], image_path="x.png")
        audit = SkillAdmissionAudit(
            "s1", GateDecision.APPLICABLE, FailureBoundaryStatus.CLEAR,
            ["pin_layout"], "yes", "yes", 0.8,
            admission_mode=AdmissionMode.NORMAL,
            skill_kind=SkillKind.DECISION_PROGRAM,
        )

        card = request_skill(
            client, sample,
            [{"skill_id":"s1", "skill_kind":"DECISION_PROGRAM"}],
            [audit], max_tokens=100,
        )

        self.assertEqual(client.calls, 2)
        self.assertEqual(card.locked_answer, "B")
        self.assertTrue(card.provenance["skill_candidate_repair_used"])
