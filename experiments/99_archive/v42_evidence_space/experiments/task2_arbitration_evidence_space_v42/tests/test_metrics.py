import json
import unittest
from dataclasses import FrozenInstanceError, replace

from pcb_aha.contracts import BundleStatus, ClauseStatus, QueryPolarity

from experiments.task2_arbitration_evidence_space_v42.metrics import (
    AblationCase,
    CandidateVerdict,
    compare_conditions,
    explicit_counterevidence,
    summarize_cases,
)


def verdict(
    source,
    answer,
    bundle_status=BundleStatus.INVALID,
    proposition_status=ClauseStatus.REFUTES,
    e_gate_valid=False,
    e_gate_explicit_disproof=False,
):
    return CandidateVerdict(
        source=source,
        answer=answer,
        bundle_status=bundle_status,
        proposition_status=proposition_status,
        e_gate_valid=e_gate_valid,
        e_gate_explicit_disproof=e_gate_explicit_disproof,
    )


def case(
    sample_id,
    gold_answer,
    final_answer,
    candidate_answers,
    candidate_verdicts=None,
    query_mode=QueryPolarity.SELECT_TRUE,
    unresolved=False,
    infrastructure_failure=False,
):
    candidate_answers = tuple(candidate_answers)
    if candidate_verdicts is None:
        candidate_verdicts = tuple(
            verdict(source, answer, proposition_status=ClauseStatus.NEI)
            for source, answer in candidate_answers
        )
    return AblationCase(
        sample_id=sample_id,
        gold_answer=gold_answer,
        final_answer=final_answer,
        query_mode=query_mode,
        candidate_answers=candidate_answers,
        candidate_verdicts=tuple(candidate_verdicts),
        unresolved=unresolved,
        infrastructure_failure=infrastructure_failure,
    )


class MetricsDataclassTests(unittest.TestCase):
    def test_input_dataclasses_are_frozen_and_defaults_are_false(self):
        candidate = CandidateVerdict(
            source="raw",
            answer="B",
            bundle_status=BundleStatus.INVALID,
            proposition_status=None,
        )
        row = case("s1", "A", "A", (("raw", "B"),))

        self.assertFalse(candidate.e_gate_valid)
        self.assertFalse(candidate.e_gate_explicit_disproof)
        self.assertFalse(row.unresolved)
        self.assertFalse(row.infrastructure_failure)
        with self.assertRaises(FrozenInstanceError):
            candidate.answer = "C"
        with self.assertRaises(FrozenInstanceError):
            row.final_answer = "A"

    def test_candidate_verdict_rejects_valid_and_explicit_e_state(self):
        with self.assertRaises(ValueError):
            verdict(
                "skill",
                "E",
                e_gate_valid=True,
                e_gate_explicit_disproof=True,
            )

    def test_e_invalid_bundle_rejects_valid_gate(self):
        with self.assertRaises(ValueError):
            verdict(
                "skill",
                "E",
                BundleStatus.INVALID,
                e_gate_valid=True,
            )

    def test_e_full_bundle_requires_valid_gate(self):
        with self.assertRaises(ValueError):
            verdict("skill", "E", BundleStatus.FULL)

    def test_e_rejects_partial_bundle(self):
        with self.assertRaises(ValueError):
            verdict("skill", "E", BundleStatus.PARTIAL)

    def test_explicit_e_disproof_requires_answer_e_and_invalid_bundle(self):
        invalid_states = (
            {"answer": "B", "bundle_status": BundleStatus.INVALID},
            {"answer": "E", "bundle_status": BundleStatus.FULL},
        )

        for state in invalid_states:
            with self.subTest(state=state):
                with self.assertRaises(ValueError):
                    verdict(
                        "skill",
                        state["answer"],
                        state["bundle_status"],
                        e_gate_explicit_disproof=True,
                    )

    def test_non_e_verdict_rejects_e_gate_valid(self):
        with self.assertRaises(ValueError):
            verdict("raw", "B", e_gate_valid=True)

    def test_ablation_case_rejects_duplicate_candidate_sources(self):
        with self.assertRaisesRegex(ValueError, "candidate source"):
            case(
                "s1",
                "A",
                "A",
                (("raw", "B"), ("raw", "C")),
                (verdict("raw", "B"), verdict("raw", "C")),
            )

    def test_ablation_case_rejects_duplicate_verdict_keys(self):
        with self.assertRaisesRegex(ValueError, "verdict key"):
            case(
                "s1",
                "A",
                "A",
                (("raw", "B"),),
                (verdict("raw", "B"), verdict("raw", "B")),
            )

    def test_ablation_case_requires_exact_candidate_verdict_mapping(self):
        invalid_mappings = {
            "missing": (
                (("baseline", "A"), ("raw", "B")),
                (verdict("baseline", "A"),),
            ),
            "extra": (
                (("baseline", "A"),),
                (verdict("baseline", "A"), verdict("raw", "B")),
            ),
            "answer mismatch": (
                (("raw", "B"),),
                (verdict("raw", "C"),),
            ),
        }

        for mismatch, (candidates, candidate_verdicts) in invalid_mappings.items():
            with self.subTest(mismatch=mismatch):
                with self.assertRaisesRegex(ValueError, "match candidate answers"):
                    case(
                        "s1",
                        "A",
                        "A",
                        candidates,
                        candidate_verdicts,
                    )

    def test_ablation_case_requires_none_final_answer_exactly_when_unresolved(self):
        invalid_states = (
            {"final_answer": None, "unresolved": False},
            {"final_answer": "A", "unresolved": True},
        )

        for state in invalid_states:
            with self.subTest(state=state):
                with self.assertRaisesRegex(ValueError, "final_answer"):
                    case(
                        "s1",
                        "A",
                        state["final_answer"],
                        (("baseline", "A"),),
                        unresolved=state["unresolved"],
                    )

    def test_infrastructure_failure_requires_unresolved_case(self):
        with self.assertRaisesRegex(ValueError, "infrastructure_failure"):
            case(
                "s1",
                "A",
                "A",
                (("baseline", "A"),),
                infrastructure_failure=True,
            )

    def test_metrics_are_frozen_and_to_dict_is_json_safe(self):
        metrics = summarize_cases([])

        with self.assertRaises(FrozenInstanceError):
            metrics.total = 1
        payload = metrics.to_dict()
        self.assertEqual(json.loads(json.dumps(payload)), payload)
        self.assertEqual(
            set(payload),
            {
                "total",
                "final_correct_count",
                "final_accuracy",
                "candidate_oracle_count",
                "candidate_oracle_accuracy",
                "selection_regret_count",
                "selection_regret_rate",
                "selection_regret_total_rate",
                "wrong_candidate_count",
                "wrong_candidate_refutation_count",
                "wrong_candidate_refutation_rate",
                "wrong_e_candidate_count",
                "e_gate_rejection_count",
                "e_gate_rejection_rate",
                "e_gate_explicit_disproof_count",
                "e_gate_explicit_disproof_rate",
                "unresolved_count",
                "infrastructure_failure_count",
            },
        )


class ExplicitCounterevidenceTests(unittest.TestCase):
    def test_select_true_requires_invalid_bundle_with_refuting_proposition(self):
        self.assertTrue(explicit_counterevidence(
            QueryPolarity.SELECT_TRUE,
            verdict("raw", "B", BundleStatus.INVALID, ClauseStatus.REFUTES),
        ))
        for bundle_status, proposition_status in (
            (BundleStatus.INVALID, ClauseStatus.SUPPORTS),
            (BundleStatus.INVALID, ClauseStatus.NEI),
            (BundleStatus.INVALID, None),
            (BundleStatus.PARTIAL, ClauseStatus.REFUTES),
            (BundleStatus.FULL, ClauseStatus.REFUTES),
        ):
            with self.subTest(
                bundle_status=bundle_status,
                proposition_status=proposition_status,
            ):
                self.assertFalse(explicit_counterevidence(
                    QueryPolarity.SELECT_TRUE,
                    verdict(
                        "raw", "B", bundle_status, proposition_status,
                    ),
                ))

    def test_select_false_requires_invalid_bundle_with_supporting_proposition(self):
        self.assertTrue(explicit_counterevidence(
            QueryPolarity.SELECT_FALSE,
            verdict("raw", "B", BundleStatus.INVALID, ClauseStatus.SUPPORTS),
        ))
        self.assertFalse(explicit_counterevidence(
            QueryPolarity.SELECT_FALSE,
            verdict("raw", "B", BundleStatus.INVALID, ClauseStatus.REFUTES),
        ))

    def test_answer_e_never_counts_as_explicit_counterevidence(self):
        candidate = verdict(
            "skill",
            "E",
            BundleStatus.INVALID,
            ClauseStatus.REFUTES,
            e_gate_explicit_disproof=True,
        )

        self.assertFalse(explicit_counterevidence(
            QueryPolarity.SELECT_TRUE, candidate,
        ))


class SummarizeCasesTests(unittest.TestCase):
    def test_zero_denominators_return_zero(self):
        payload = summarize_cases([]).to_dict()

        self.assertEqual(payload["total"], 0)
        for name, value in payload.items():
            if name.endswith("accuracy") or name.endswith("rate"):
                self.assertEqual(value, 0.0, name)

    def test_all_counts_and_rates_follow_occurrence_level_formulas(self):
        rows = [
            case(
                "s1",
                "A",
                "A",
                (("baseline", "A"), ("raw", "B"), ("skill", "E")),
                (
                    verdict(
                        "baseline", "A", BundleStatus.FULL,
                        ClauseStatus.SUPPORTS,
                    ),
                    verdict("raw", "B"),
                    verdict(
                        "skill", "E", BundleStatus.INVALID,
                        ClauseStatus.NEI,
                    ),
                ),
            ),
            case(
                "s2",
                "B",
                "A",
                (("baseline", "B"), ("raw", "C"), ("skill", "C")),
                (
                    verdict(
                        "baseline", "B", BundleStatus.FULL,
                        ClauseStatus.SUPPORTS,
                    ),
                    verdict(
                        "raw", "C", BundleStatus.INVALID,
                        ClauseStatus.SUPPORTS,
                    ),
                    verdict(
                        "skill", "C", BundleStatus.INVALID,
                        ClauseStatus.NEI,
                    ),
                ),
                query_mode=QueryPolarity.SELECT_FALSE,
            ),
            case(
                "s3",
                "E",
                None,
                (("baseline", "A"), ("skill", "E")),
                (
                    verdict("baseline", "A"),
                    verdict(
                        "skill", "E", BundleStatus.FULL, ClauseStatus.NEI,
                        e_gate_valid=True,
                    ),
                ),
                unresolved=True,
                infrastructure_failure=True,
            ),
            case(
                "s4",
                "D",
                None,
                (("baseline", "C"),),
                (verdict(
                    "baseline", "C", BundleStatus.INVALID, ClauseStatus.NEI,
                ),),
                unresolved=True,
            ),
        ]

        metrics = summarize_cases(rows)

        self.assertEqual(metrics.total, 4)
        self.assertEqual(metrics.final_correct_count, 1)
        self.assertEqual(metrics.final_accuracy, 0.25)
        self.assertEqual(metrics.candidate_oracle_count, 3)
        self.assertEqual(metrics.candidate_oracle_accuracy, 0.75)
        self.assertEqual(metrics.selection_regret_count, 2)
        self.assertAlmostEqual(metrics.selection_regret_rate, 2 / 3)
        self.assertEqual(metrics.selection_regret_total_rate, 0.5)
        self.assertEqual(metrics.wrong_candidate_count, 5)
        self.assertEqual(metrics.wrong_candidate_refutation_count, 3)
        self.assertEqual(metrics.wrong_candidate_refutation_rate, 0.6)
        self.assertEqual(metrics.wrong_e_candidate_count, 1)
        self.assertEqual(metrics.e_gate_rejection_count, 1)
        self.assertEqual(metrics.e_gate_rejection_rate, 1.0)
        self.assertEqual(metrics.e_gate_explicit_disproof_count, 0)
        self.assertEqual(metrics.e_gate_explicit_disproof_rate, 0.0)
        self.assertEqual(metrics.unresolved_count, 2)
        self.assertEqual(metrics.infrastructure_failure_count, 1)

    def test_wrong_candidate_counts_each_source_occurrence(self):
        row = case(
            "s1",
            "A",
            "A",
            (("raw", "B"), ("skill", "B")),
            (
                verdict("raw", "B"),
                verdict(
                    "skill", "B", BundleStatus.INVALID, ClauseStatus.NEI,
                ),
            ),
        )

        metrics = summarize_cases([row])

        self.assertEqual(metrics.wrong_candidate_count, 2)
        self.assertEqual(metrics.wrong_candidate_refutation_count, 1)
        self.assertEqual(metrics.wrong_candidate_refutation_rate, 0.5)

    def test_duplicate_sample_ids_are_rejected(self):
        first = case("duplicate", "A", "A", (("baseline", "A"),))
        second = case("duplicate", "B", "B", (("baseline", "B"),))

        with self.assertRaisesRegex(ValueError, "duplicate sample_id"):
            summarize_cases([first, second])

    def test_e_rejection_and_explicit_disproof_are_independent_metrics(self):
        row = case(
            "s1",
            "A",
            None,
            (("one", "E"), ("two", "E"), ("three", "E")),
            (
                verdict("one", "E", proposition_status=ClauseStatus.NEI),
                verdict(
                    "two", "E", proposition_status=ClauseStatus.NEI,
                    e_gate_explicit_disproof=True,
                ),
                verdict(
                    "three", "E", BundleStatus.FULL, ClauseStatus.NEI,
                    e_gate_valid=True,
                ),
            ),
            unresolved=True,
        )

        metrics = summarize_cases([row])

        self.assertEqual(metrics.wrong_candidate_count, 0)
        self.assertEqual(metrics.wrong_e_candidate_count, 3)
        self.assertEqual(metrics.e_gate_rejection_count, 2)
        self.assertAlmostEqual(metrics.e_gate_rejection_rate, 2 / 3)
        self.assertEqual(metrics.e_gate_explicit_disproof_count, 1)
        self.assertAlmostEqual(metrics.e_gate_explicit_disproof_rate, 1 / 3)


class CompareConditionsTests(unittest.TestCase):
    def setUp(self):
        candidates = (("baseline", "A"), ("raw", "B"))
        shared_verdicts = (
            verdict(
                "baseline", "A", BundleStatus.FULL, ClauseStatus.SUPPORTS,
            ),
            verdict("raw", "B"),
        )
        private_verdicts = (
            verdict(
                "baseline", "A", BundleStatus.FULL, ClauseStatus.SUPPORTS,
            ),
            verdict(
                "raw", "B", BundleStatus.INVALID, ClauseStatus.NEI,
            ),
        )
        self.shared = [
            case("both-correct", "A", "A", candidates, shared_verdicts),
            case("shared-only", "A", "A", candidates, shared_verdicts),
            case("private-only", "A", "B", candidates, shared_verdicts),
            case(
                "both-wrong", "A", None, candidates, shared_verdicts,
                unresolved=True,
            ),
        ]
        self.private = [
            case("both-correct", "A", "A", candidates, private_verdicts),
            case("shared-only", "A", "B", candidates, private_verdicts),
            case("private-only", "A", "A", candidates, private_verdicts),
            case(
                "both-wrong", "A", None, candidates, private_verdicts,
                unresolved=True,
            ),
        ]

    def test_comparison_returns_metrics_deltas_paired_table_and_case_rows(self):
        result = compare_conditions(self.shared, self.private)

        self.assertEqual(result["shared"]["final_accuracy"], 0.5)
        self.assertEqual(result["private"]["final_accuracy"], 0.5)
        self.assertEqual(
            result["paired_outcomes"],
            {
                "both_correct": 1,
                "shared_only_correct": 1,
                "private_only_correct": 1,
                "both_wrong": 1,
            },
        )
        self.assertEqual(
            result["delta_private_minus_shared"]["final_accuracy"], 0.0,
        )
        self.assertEqual(
            result["delta_private_minus_shared"]["selection_regret_rate"],
            0.0,
        )
        self.assertEqual(
            result["delta_private_minus_shared"]
            ["wrong_candidate_refutation_rate"],
            -1.0,
        )
        self.assertEqual(
            result["per_case"][1],
            {
                "sample_id": "shared-only",
                "gold_answer": "A",
                "shared_final_answer": "A",
                "private_final_answer": "B",
                "shared_correct": True,
                "private_correct": False,
            },
        )
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_comparison_rejects_length_order_gold_and_candidate_mismatches(self):
        mismatches = {
            "length": self.private[:-1],
            "sample order": [self.private[1], self.private[0], *self.private[2:]],
            "gold": [replace(self.private[0], gold_answer="B"), *self.private[1:]],
            "candidates": [
                replace(
                    self.private[0],
                    candidate_answers=(("baseline", "A"), ("raw", "C")),
                    candidate_verdicts=(
                        self.private[0].candidate_verdicts[0],
                        verdict(
                            "raw", "C", BundleStatus.INVALID,
                            ClauseStatus.NEI,
                        ),
                    ),
                ),
                *self.private[1:],
            ],
        }

        for mismatch, private_rows in mismatches.items():
            with self.subTest(mismatch=mismatch):
                with self.assertRaises(ValueError):
                    compare_conditions(self.shared, private_rows)

    def test_comparison_rejects_query_mode_mismatch(self):
        private_rows = [
            replace(
                self.private[0],
                query_mode=QueryPolarity.SELECT_FALSE,
            ),
            *self.private[1:],
        ]

        with self.assertRaisesRegex(ValueError, "query modes differ"):
            compare_conditions(self.shared, private_rows)

    def test_comparison_rejects_duplicate_ids_in_either_condition(self):
        shared_duplicate = [
            self.shared[0],
            replace(self.shared[1], sample_id=self.shared[0].sample_id),
            *self.shared[2:],
        ]
        private_duplicate = [
            self.private[0],
            replace(self.private[1], sample_id=self.private[0].sample_id),
            *self.private[2:],
        ]

        with self.assertRaisesRegex(ValueError, "shared.*duplicate sample_id"):
            compare_conditions(shared_duplicate, self.private)
        with self.assertRaisesRegex(ValueError, "private.*duplicate sample_id"):
            compare_conditions(self.shared, private_duplicate)


if __name__ == "__main__":
    unittest.main()
