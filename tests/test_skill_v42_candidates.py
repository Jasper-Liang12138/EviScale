import unittest
from types import SimpleNamespace

from pcb_aha.adapters.task2.hypotheses import (
    SkillCandidateValidationError,
    compile_task2_hypothesis,
    enforce_skill_candidate,
    request_skill,
)
from pcb_aha.contracts import (
    AdmissionMode,
    SourceHypothesis,
    FailureBoundaryStatus,
    GateDecision,
)
from pcb_aha.adapters.task2.contracts import SkillAdmissionAudit, SkillKind


def _payload(answer="C", mapped_option="C", intermediate_concept="three-pin package"):
    return {
        "answer": answer,
        "skill_uses": [
            {
                "skill_id": "decision-family",
                "observed_fields": ["pin_count", "package_shape"],
                "operation_result": "three visible pins and a D-shaped body",
                "intermediate_concept": intermediate_concept,
                "mapped_option": mapped_option,
            }
        ],
        "observations": [{"id": "O1", "text": "Three pins are visible.", "dimension": "pin_count"}],
        "claims": [],
    }


class SkillV42CandidateTests(unittest.TestCase):
    sample = SimpleNamespace(
        question="Which family?",
        options=[["A", "SOIC"], ["B", "DIP"], ["C", "TO-92"], ["D", "SOT-23"], ["E", "None"]],
        image_path="x.png",
    )

    def test_skill_candidate_rejects_e_even_with_ruleouts(self):
        card = compile_task2_hypothesis("skill", _payload(answer="E", mapped_option="E"), self.sample)

        guarded = enforce_skill_candidate(
            card,
            admitted_skill_ids={"decision-family"},
            decision_skill_ids={"decision-family"},
        )

        self.assertIsNone(guarded.locked_answer)
        self.assertIn("skill_answer_must_be_a_to_d", guarded.diagnostics)

    def test_skill_candidate_requires_decision_program_use(self):
        card = compile_task2_hypothesis("skill", _payload(), self.sample)

        guarded = enforce_skill_candidate(
            card,
            admitted_skill_ids={"decision-family"},
            decision_skill_ids=set(),
        )

        self.assertIsNone(guarded.locked_answer)
        self.assertIn("missing_decision_skill_use", guarded.diagnostics)

    def test_skill_candidate_requires_matching_option_and_intermediate_concept(self):
        wrong_mapping = compile_task2_hypothesis("skill", _payload(mapped_option="B"), self.sample)
        missing_concept = compile_task2_hypothesis("skill", _payload(intermediate_concept=""), self.sample)

        wrong_mapping = enforce_skill_candidate(
            wrong_mapping,
            admitted_skill_ids={"decision-family"},
            decision_skill_ids={"decision-family"},
        )
        missing_concept = enforce_skill_candidate(
            missing_concept,
            admitted_skill_ids={"decision-family"},
            decision_skill_ids={"decision-family"},
        )

        self.assertIn("skill_use_option_mismatch", wrong_mapping.diagnostics)
        self.assertIn("missing_decision_intermediate_concept", missing_concept.diagnostics)

    def test_request_skill_repairs_once_then_raises_on_second_invalid_output(self):
        payloads = iter([
            _payload(answer="E", mapped_option="E"),
            _payload(answer="E", mapped_option="E"),
        ])

        class Client:
            def __init__(self):
                self.calls = 0

            def json(self, **kwargs):
                self.calls += 1
                return SimpleNamespace(payload=next(payloads))

        client = Client()
        sample = SimpleNamespace(
            question="Which family?",
            options=[["A", "SOIC"], ["B", "DIP"], ["C", "TO-92"], ["D", "SOT-23"], ["E", "None"]],
            image_path="x.png",
        )
        audit = SkillAdmissionAudit(
            "decision-family",
            GateDecision.APPLICABLE,
            FailureBoundaryStatus.CLEAR,
            ["pin_count"],
            "yes",
            "yes",
            0.9,
            admission_mode=AdmissionMode.NORMAL,
            skill_kind=SkillKind.DECISION_PROGRAM,
        )

        with self.assertRaises(SkillCandidateValidationError):
            request_skill(
                client,
                sample,
                [{"skill_id": "decision-family", "skill_kind": "DECISION_PROGRAM"}],
                [audit],
                max_tokens=100,
            )

        self.assertEqual(client.calls, 2)


if __name__ == "__main__":
    unittest.main()
