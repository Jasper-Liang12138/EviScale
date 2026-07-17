import unittest

from pcb_aha.adapters.task2.semantics import Task2SemanticsPolicy
from pcb_aha.contracts import BundleStatus, ClauseLogic, ClauseStatus, QueryPolarity
from pcb_aha.stages.evidence_adjudication import build_answer_bundles


def frozen_parse_program_option_clauses(options, *, proposed_answers, diagnostics):
    return Task2SemanticsPolicy().parse_program_option_clauses(
        options, proposed_answers=proposed_answers, diagnostics=diagnostics
    )


def frozen_build_answer_bundles(proposed, clauses, alignments, *, semantics):
    bundles = build_answer_bundles(set(proposed) - {"E"}, clauses, alignments, semantics=semantics)
    if "E" in proposed:
        bundles["E"] = Task2SemanticsPolicy().evaluate_e_gate(
            set(proposed), clauses, alignments, query_mode=semantics.polarity
        )
    return bundles


class Task2SemanticsTests(unittest.TestCase):
    def setUp(self):
        self.policy = Task2SemanticsPolicy()

    def test_clause_parser_and_diagnostics_match_frozen_behavior(self):
        options = {
            "A": "power management, sensor applications",
            "B": "left and right",
            "C": "dual inline and eight pins",
            "D": "SOIC",
        }
        old_diagnostics = []
        new_diagnostics = []
        old = frozen_parse_program_option_clauses(
            options,
            proposed_answers={"A", "B", "C", "D", "E"},
            diagnostics=old_diagnostics,
        )
        new = self.policy.parse_program_option_clauses(
            options,
            proposed_answers={"A", "B", "C", "D", "E"},
            diagnostics=new_diagnostics,
        )

        self.assertEqual(new, old)
        self.assertEqual(new_diagnostics, old_diagnostics)
        self.assertEqual(new["A"][0].logic, ClauseLogic.OR_ALTERNATIVE)
        self.assertTrue(new_diagnostics[1].fallback_used)

    def test_e_gate_matches_frozen_select_true_and_false_behavior(self):
        clauses = self.policy.parse_program_option_clauses(
            {answer: f"option {answer}" for answer in "ABCD"},
            proposed_answers=set("ABCDE"),
        )
        refuted = {
            answer: {
                rows[0].clause_id: {
                    "status": ClauseStatus.REFUTES.value,
                    "argument_ids": [],
                }
            }
            for answer, rows in clauses.items()
        }
        supported = {
            answer: {
                rows[0].clause_id: {
                    "status": ClauseStatus.SUPPORTS.value,
                    "argument_ids": [],
                }
            }
            for answer, rows in clauses.items()
        }
        for mode, alignments in (
            (QueryPolarity.SELECT_TRUE, refuted),
            (QueryPolarity.SELECT_FALSE, supported),
        ):
            old = frozen_build_answer_bundles(
                set("ABCDE"),
                clauses,
                alignments,
                semantics=self.policy.question_semantics(mode, "test"),
            )
            new = self.policy.evaluate_e_gate(
                set("ABCDE"), clauses, alignments, query_mode=mode
            )
            self.assertEqual(new, old["E"])
            self.assertEqual(new.status, BundleStatus.FULL)
            self.assertTrue(new.special_rule_valid)

    def test_answer_validation_is_owned_by_task2(self):
        self.assertEqual(self.policy.normalize_answer(" c "), "C")
        self.assertIsNone(self.policy.normalize_answer("Z"))
        self.assertEqual(self.policy.legal_answer_ids, frozenset("ABCDE"))


if __name__ == "__main__":
    unittest.main()
