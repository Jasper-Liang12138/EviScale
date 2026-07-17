import inspect
import unittest

from pcb_aha.adapters.task2.semantics import Task2SemanticsPolicy
from pcb_aha import pipeline
from pcb_aha.stages import evidence_adjudication as adjudication


class FrozenV42ContractTests(unittest.TestCase):
    def test_task2_uses_program_grounded_clauses(self):
        clauses = Task2SemanticsPolicy().parse_program_option_clauses(
            {"C": "Vertical arrangement"}, proposed_answers={"C"}
        )
        self.assertEqual(clauses["C"][0].text, "Vertical arrangement")
        self.assertEqual(clauses["C"][0].logic.value, "AND_REQUIRED")

    def test_alignment_uses_clause_support_status(self):
        clauses = Task2SemanticsPolicy().parse_program_option_clauses(
            {"C": "Vertical arrangement"}, proposed_answers={"C"}
        )
        aligned = adjudication.align_evidence_to_candidates(
            {
                "query_mode": "SELECT_TRUE",
                "arguments": [{
                    "id": "A1", "observation_ids": ["AO1"],
                    "dimension": "pin_layout", "answer": "C", "clause_id": "C_CL1",
                }],
                "alignments": {"C": {"C_CL1": {"status": "SUPPORTS", "argument_ids": ["A1"]}}},
            },
            clauses=clauses,
            verified_observation_ids={"AO1"},
        )
        self.assertEqual(aligned["alignments"]["C"]["C_CL1"]["status"], "SUPPORTS")

    def test_pipeline_has_no_stanza_runtime_dependency(self):
        source = inspect.getsource(pipeline)
        self.assertNotIn("StanzaSemanticParser", source)
        self.assertNotIn("semantic_parser", source)


if __name__ == "__main__":
    unittest.main()
