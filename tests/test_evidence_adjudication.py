import unittest

from pcb_aha.stages.evidence_adjudication import (
    align_evidence_to_candidates, build_answer_bundles as build_core_bundles,
    run_forced_choice, select_by_evidence,
)
from pcb_aha.adapters.task2.semantics import Task2SemanticsPolicy
from pcb_aha.contracts import (
    BundleStatus, CCEADecision, ClauseStatus, DecisionStatus,
    QueryPolarity, QuestionSemantics,
)
from pcb_aha.adapters.task2.legacy_prompts import alignment


_SEMANTICS = Task2SemanticsPolicy()
parse_program_option_clauses = _SEMANTICS.parse_program_option_clauses
align_evidence_to_answers = align_evidence_to_candidates


def build_answer_bundles(proposed, clauses, alignments, *, semantics=None):
    semantics = semantics or QuestionSemantics(QueryPolarity.SELECT_TRUE, "default")
    bundles = build_core_bundles(
        set(proposed) - {"E"}, clauses, alignments, semantics=semantics
    )
    if "E" in proposed:
        bundles["E"] = _SEMANTICS.evaluate_e_gate(
            set(proposed), clauses, alignments, query_mode=semantics.polarity
        )
    return bundles


class FusionTests(unittest.TestCase):
    def test_alignment_prompt_contains_complete_answer_scoped_schema(self):
        clauses = parse_program_option_clauses(
            {"C": "Vertical arrangement"}, proposed_answers={"C"}
        )

        prompt = alignment(
            "How are the pins arranged?",
            {"C": "Vertical arrangement"}.items(),
            {"C"},
            clauses,
            [],
        )

        self.assertIn('"arguments": [', prompt)
        self.assertIn('"alignments": {', prompt)
        self.assertIn('"query_mode": "SELECT_TRUE|SELECT_FALSE"', prompt)
        self.assertIn('"C_CL1": {', prompt)
        self.assertNotIn('"e_ruleout":', prompt)

    def test_alignment_requires_query_mode(self):
        clauses = parse_program_option_clauses(
            {"C": "Vertical arrangement"}, proposed_answers={"C"}
        )

        with self.assertRaisesRegex(ValueError, "query_mode"):
            align_evidence_to_answers(
                {"arguments": [], "alignments": {}},
                clauses=clauses,
                verified_observation_ids=set(),
            )

    def test_alignment_sanitizes_unlocked_answers_and_invalid_evidence(self):
        clauses = parse_program_option_clauses(
            {"B": "Vertical", "C": "Triangular"}, proposed_answers={"B", "C"}
        )
        payload = {
            "query_mode": "SELECT_TRUE",
            "arguments": [
                {"id": "A1", "observation_ids": ["AO1"], "dimension": "layout", "answer": "C", "clause_id": "C_CL1"},
                {"id": "A2", "observation_ids": ["AO9"], "dimension": "layout", "answer": "B", "clause_id": "B_CL1"},
                {"id": "A3", "observation_ids": ["AO1"], "dimension": "layout", "answer": "D", "clause_id": "D_CL1"},
            ],
            "alignments": {
                "B": {"B_CL1": {"status": "SUPPORTS", "argument_ids": ["A2"]}},
                "C": {"C_CL1": {"status": "SUPPORTS", "argument_ids": ["A1"]}},
                "D": {"D_CL1": {"status": "SUPPORTS", "argument_ids": ["A3"]}},
            },
        }

        aligned = align_evidence_to_answers(
            payload, clauses=clauses, verified_observation_ids={"AO1"}
        )

        self.assertEqual(aligned["query_mode"], QueryPolarity.SELECT_TRUE)
        self.assertEqual([row.answer for row in aligned["arguments"]], ["C"])
        self.assertEqual(aligned["alignments"]["B"]["B_CL1"]["status"], "NEI")
        self.assertNotIn("D", aligned["alignments"])

    def test_option_parser_marks_functional_list_as_or(self):
        clauses = parse_program_option_clauses({"B":"Power MOSFETs, power converters, synchronous rectifiers"}, proposed_answers={"B"})
        self.assertTrue(all(row.logic.value == "OR_ALTERNATIVE" for row in clauses["B"]))

    def test_full_beats_partial_without_source_identity(self):
        bundles = {
            "B": {"status":BundleStatus.PARTIAL, "argument_ids":["X"]},
            "C": {"status":BundleStatus.FULL, "argument_ids":["Y"]},
        }
        decision = select_by_evidence(bundles, proposed_answers={"B", "C"})
        self.assertEqual(decision.final_answer, "C")
        self.assertEqual(decision.status, DecisionStatus.RESOLVED_BY_EVIDENCE)

    def test_or_alternative_needs_one_supported_clause(self):
        clauses = parse_program_option_clauses({"B":"Power MOSFETs, power converters"}, proposed_answers={"B"})
        alignment = {"B": {clauses["B"][0].clause_id: {"status":ClauseStatus.SUPPORTS.value,"argument_ids":["A1"]}}}
        bundle = build_answer_bundles({"B"}, clauses, alignment)["B"]
        self.assertEqual(bundle.status, BundleStatus.FULL)

    def test_structural_guard_falls_back_when_and_split_creates_fragment(self):
        diagnostics = []
        text = "Left and right each one pair of pins, upper and lower two circular pads with same number"

        clauses = parse_program_option_clauses(
            {"D": text}, proposed_answers={"D"}, diagnostics=diagnostics,
        )

        self.assertEqual([row.text for row in clauses["D"]], [text])
        self.assertTrue(diagnostics[0].fallback_used)
        self.assertIn("Left", diagnostics[0].rejected_parts)

    def test_select_false_maps_refuted_required_clause_to_full(self):
        clauses = parse_program_option_clauses(
            {"D": "Numbering order is reversed"}, proposed_answers={"D"}
        )
        alignment = {"D": {"D_CL1": {"status": "REFUTES", "argument_ids": ["A1"]}}}

        bundle = build_answer_bundles(
            {"D"}, clauses, alignment,
            semantics=QuestionSemantics(QueryPolarity.SELECT_FALSE, "negative_selection"),
        )["D"]

        self.assertEqual(bundle.status, BundleStatus.FULL)

    def test_select_true_e_gate_requires_all_a_d_to_be_refuted(self):
        clauses = parse_program_option_clauses(
            {answer: f"Option {answer}" for answer in "ABCD"},
            proposed_answers=set("ABCD"),
        )
        alignments = {
            answer: {f"{answer}_CL1": {"status": "REFUTES", "argument_ids": [f"ARG{answer}"]}}
            for answer in "ABC"
        }
        alignments["D"] = {"D_CL1": {"status": "NEI", "argument_ids": []}}

        bundles = build_answer_bundles(
            {"E"}, clauses, alignments,
            semantics=QuestionSemantics(QueryPolarity.SELECT_TRUE, "alignment_vlm"),
        )

        self.assertEqual(bundles["E"].status, BundleStatus.INVALID)
        self.assertFalse(bundles["E"].special_rule_valid)

    def test_select_false_e_gate_requires_all_a_d_to_be_supported(self):
        clauses = parse_program_option_clauses(
            {answer: f"Option {answer}" for answer in "ABCD"},
            proposed_answers=set("ABCD"),
        )
        alignments = {
            answer: {f"{answer}_CL1": {"status": "SUPPORTS", "argument_ids": [f"ARG{answer}"]}}
            for answer in "ABCD"
        }

        bundle = build_answer_bundles(
            {"E"}, clauses, alignments,
            semantics=QuestionSemantics(QueryPolarity.SELECT_FALSE, "alignment_vlm"),
        )["E"]

        self.assertTrue(bundle.special_rule_valid)
        self.assertEqual(bundle.status, BundleStatus.FULL)

    def test_forced_choice_becomes_formal_answer_and_keeps_evidence_unresolved(self):
        decision = CCEADecision(
            status=DecisionStatus.UNRESOLVED,
            final_answer=None,
            evidence_status=DecisionStatus.UNRESOLVED,
            tied_answers=["B", "C"],
        )

        resolved = run_forced_choice(
            decision,
            {"winner": "C", "observation": "Triangular pins", "reason": "Visible layout"},
        )

        self.assertEqual(resolved.status, DecisionStatus.RESOLVED_BY_FORCED_CHOICE)
        self.assertEqual(resolved.final_answer, "C")
        self.assertEqual(resolved.evidence_status, DecisionStatus.UNRESOLVED)
        self.assertTrue(resolved.forced_choice_used)
        self.assertEqual(resolved.tied_answers, ["B", "C"])

    def test_forced_choice_rejects_winner_outside_tied_answers(self):
        decision = CCEADecision(
            status=DecisionStatus.UNRESOLVED,
            final_answer=None,
            evidence_status=DecisionStatus.UNRESOLVED,
            tied_answers=["B", "C"],
        )

        resolved = run_forced_choice(decision, {"winner": "A"})

        self.assertEqual(resolved.status, DecisionStatus.UNRESOLVED)
        self.assertIsNone(resolved.final_answer)
