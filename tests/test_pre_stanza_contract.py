import inspect
import unittest

from pcb_aha import evidence_adjudication as adjudication
from pcb_aha import pipeline


class PreStanzaContractTests(unittest.TestCase):
    def test_task2_uses_program_grounded_clauses(self):
        self.assertTrue(hasattr(adjudication, "parse_program_option_clauses"))
        clauses = adjudication.parse_program_option_clauses(
            {"C": "Vertical arrangement"}, proposed_answers={"C"}
        )
        self.assertEqual(clauses["C"][0].text, "Vertical arrangement")
        self.assertEqual(clauses["C"][0].logic.value, "AND_REQUIRED")

    def test_alignment_uses_clause_support_status(self):
        clauses = adjudication.parse_program_option_clauses(
            {"C": "Vertical arrangement"}, proposed_answers={"C"}
        )
        payload = {
            "query_mode": "SELECT_TRUE",
            "arguments": [
                {
                    "id": "A1",
                    "observation_ids": ["AO1"],
                    "dimension": "pin_layout",
                    "answer": "C",
                    "clause_id": "C_CL1",
                }
            ],
            "alignments": {
                "C": {
                    "C_CL1": {
                        "status": "SUPPORTS",
                        "argument_ids": ["A1"],
                    }
                }
            },
        }
        aligned = adjudication.align_evidence_to_answers(
            payload, clauses=clauses, verified_observation_ids={"AO1"}
        )
        self.assertEqual(aligned["alignments"]["C"]["C_CL1"]["status"], "SUPPORTS")

    def test_task2_pipeline_has_no_stanza_runtime_dependency(self):
        source = inspect.getsource(pipeline)
        self.assertNotIn("StanzaSemanticParser", source)
        self.assertNotIn("parse_question_semantics", source)
        self.assertNotIn("semantic_parser", inspect.signature(pipeline._run_adjudication).parameters)


if __name__ == "__main__":
    unittest.main()
