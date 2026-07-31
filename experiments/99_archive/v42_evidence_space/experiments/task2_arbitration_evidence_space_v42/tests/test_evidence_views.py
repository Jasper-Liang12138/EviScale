import copy
import unittest
from types import SimpleNamespace

from pcb_aha.contracts import AtomicObservation, ObservationStatus, SourceHypothesis

from experiments.task2_arbitration_evidence_space_v42.evidence_views import (
    EvidenceScope,
    PrivateEvidenceView,
    assert_private_view_integrity,
    private_evidence_views,
    shared_evidence_view,
)


class EvidenceViewTests(unittest.TestCase):
    def setUp(self):
        self.baseline_only = AtomicObservation(
            "AO2", "Two pins are visible", "pin_count", ["baseline"],
            ObservationStatus.VERIFIED, "two visible pins",
        )
        self.semantic_duplicate = AtomicObservation(
            "AO1", "Pins form a triangle", "pin_layout", ["baseline", "raw"],
            ObservationStatus.VERIFIED, "triangular layout",
        )
        self.raw_only = AtomicObservation(
            "AO3", "The package is black", "appearance", ["raw"],
            ObservationStatus.VERIFIED, "black package body",
        )
        self.unknown = AtomicObservation(
            "AO4", "A label may be visible", "marking", ["baseline"],
            ObservationStatus.UNKNOWN,
        )
        self.refuted = AtomicObservation(
            "AO5", "Four pads are visible", "pad_count", ["raw"],
            ObservationStatus.REFUTED,
        )
        self.observations = [
            self.baseline_only,
            self.semantic_duplicate,
            self.unknown,
            self.raw_only,
            self.refuted,
        ]
        self.cards = {
            "baseline": SourceHypothesis("baseline", "A"),
            "raw": SourceHypothesis("raw", "B"),
            "skill": SourceHypothesis("skill", None, abstain=True),
        }

    def test_evidence_scope_has_shared_and_private_members(self):
        self.assertEqual(EvidenceScope.SHARED.value, "SHARED")
        self.assertEqual(EvidenceScope.PRIVATE.value, "PRIVATE")

    def test_shared_view_returns_only_verified_observations_in_input_order(self):
        result = shared_evidence_view(self.observations)

        self.assertEqual(
            [row.observation_id for row in result], ["AO2", "AO1", "AO3"],
        )
        self.assertIs(result[0], self.baseline_only)
        self.assertIs(result[1], self.semantic_duplicate)
        self.assertIs(result[2], self.raw_only)

    def test_private_views_prevent_cross_source_leakage_and_preserve_order(self):
        views = private_evidence_views(self.cards, self.observations, "trace-123")

        self.assertEqual([view.source for view in views], ["baseline", "raw"])
        self.assertEqual(views[0].evidence_ids, ("AO2", "AO1"))
        self.assertEqual(views[1].evidence_ids, ("AO1", "AO3"))
        self.assertNotIn(self.raw_only, views[0].evidence_rows)
        self.assertNotIn(self.baseline_only, views[1].evidence_rows)
        self.assertTrue(all(view.source_trace_digest == "trace-123" for view in views))

    def test_semantic_duplicate_is_visible_in_each_proposing_private_view(self):
        views = private_evidence_views(self.cards, self.observations, "trace-123")

        by_source = {view.source: view for view in views}
        self.assertIs(by_source["baseline"].evidence_rows[1], self.semantic_duplicate)
        self.assertIs(by_source["raw"].evidence_rows[0], self.semantic_duplicate)

    def test_active_source_with_zero_verified_private_evidence_is_retained(self):
        cards = dict(self.cards)
        cards["empty"] = SourceHypothesis("empty", "C")

        views = private_evidence_views(cards, self.observations, "trace-123")

        self.assertEqual(
            [view.source for view in views], ["baseline", "raw", "empty"],
        )
        self.assertEqual(views[2].evidence_ids, ())
        self.assertEqual(views[2].evidence_rows, ())

    def test_abstaining_and_no_answer_sources_are_omitted(self):
        cards = dict(self.cards)
        cards["abstaining"] = SourceHypothesis("abstaining", "C", abstain=True)
        cards["no_answer"] = SourceHypothesis("no_answer", None)

        views = private_evidence_views(cards, self.observations, "trace-123")

        self.assertEqual([view.source for view in views], ["baseline", "raw"])

    def test_mapping_and_object_cards_both_fall_back_to_answer(self):
        cards = {
            "mapping": {"answer": "A", "abstain": False},
            "object": SimpleNamespace(answer="B", abstain=False),
            "mapping_abstain": {"answer": "C", "abstain": True},
            "object_abstain": SimpleNamespace(answer="D", abstain=True),
        }

        views = private_evidence_views(cards, self.observations, "trace-123")

        self.assertEqual([view.source for view in views], ["mapping", "object"])

    def test_private_view_collections_are_tuples(self):
        views = private_evidence_views(self.cards, self.observations, "trace-123")

        self.assertTrue(all(isinstance(view.evidence_ids, tuple) for view in views))
        self.assertTrue(all(isinstance(view.evidence_rows, tuple) for view in views))

    def test_building_views_does_not_mutate_or_copy_atomic_observations(self):
        before = copy.deepcopy(self.observations)
        object_ids = [id(row) for row in self.observations]

        shared = shared_evidence_view(self.observations)
        private = private_evidence_views(self.cards, self.observations, "trace-123")

        self.assertEqual(self.observations, before)
        self.assertEqual([id(row) for row in self.observations], object_ids)
        self.assertTrue(all(row in self.observations for row in shared))
        self.assertTrue(
            all(any(row is original for original in self.observations)
                for view in private for row in view.evidence_rows)
        )

    def test_integrity_rejects_unknown_nonverified_and_incompatible_observations(self):
        unknown_row = AtomicObservation(
            "AO9", "Unregistered", "other", ["baseline"],
            ObservationStatus.VERIFIED,
        )
        invalid_views = {
            "unknown": PrivateEvidenceView(
                "baseline", ("AO9",), (unknown_row,), "trace-123",
            ),
            "non-verified": PrivateEvidenceView(
                "baseline", ("AO4",), (self.unknown,), "trace-123",
            ),
            "provenance-incompatible": PrivateEvidenceView(
                "baseline", ("AO3",), (self.raw_only,), "trace-123",
            ),
        }

        for failure, view in invalid_views.items():
            with self.subTest(failure=failure):
                with self.assertRaises(ValueError):
                    assert_private_view_integrity([view], self.observations)

    def test_integrity_accepts_generated_private_views(self):
        views = private_evidence_views(self.cards, self.observations, "trace-123")

        self.assertIsNone(assert_private_view_integrity(views, self.observations))

    def test_integrity_rejects_duplicate_canonical_observation_ids(self):
        duplicate = copy.deepcopy(self.baseline_only)

        with self.assertRaisesRegex(ValueError, "duplicate observation_id"):
            assert_private_view_integrity(
                [], [self.baseline_only, duplicate],
            )

    def test_integrity_rejects_duplicate_evidence_ids_with_canonical_rows(self):
        view = PrivateEvidenceView(
            "baseline",
            (self.baseline_only.observation_id, self.baseline_only.observation_id),
            (self.baseline_only, self.baseline_only),
            "trace-123",
        )

        with self.assertRaisesRegex(ValueError, "duplicate evidence_id"):
            assert_private_view_integrity([view], self.observations)

    def test_integrity_rejects_substituted_refuted_row_with_known_id(self):
        substituted = AtomicObservation(
            self.baseline_only.observation_id,
            self.baseline_only.text,
            self.baseline_only.dimension,
            ["baseline"],
            ObservationStatus.REFUTED,
        )
        view = PrivateEvidenceView(
            "baseline", (self.baseline_only.observation_id,), (substituted,),
            "trace-123",
        )

        with self.assertRaises(ValueError):
            assert_private_view_integrity([view], self.observations)

    def test_integrity_rejects_substituted_incompatible_provenance_with_known_id(self):
        substituted = AtomicObservation(
            self.baseline_only.observation_id,
            self.baseline_only.text,
            self.baseline_only.dimension,
            ["raw"],
            ObservationStatus.VERIFIED,
        )
        view = PrivateEvidenceView(
            "baseline", (self.baseline_only.observation_id,), (substituted,),
            "trace-123",
        )

        with self.assertRaises(ValueError):
            assert_private_view_integrity([view], self.observations)

    def test_integrity_rejects_copied_row_with_known_id(self):
        copied = copy.deepcopy(self.baseline_only)
        view = PrivateEvidenceView(
            "baseline", (self.baseline_only.observation_id,), (copied,),
            "trace-123",
        )

        self.assertIsNot(copied, self.baseline_only)
        with self.assertRaises(ValueError):
            assert_private_view_integrity([view], self.observations)


if __name__ == "__main__":
    unittest.main()
