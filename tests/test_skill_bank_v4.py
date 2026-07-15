import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from skill_builders.task2.v42.runner import load_jsonl_map as load_signatures

from skill_builders.task2.v42.grouping import (
    SkillCardV4, build_induction_groups, build_primitive_rows,
    build_validated_skill_bank, deduplicate_skill_rows,
    partition_question_intent, stable_skill_id, validate_skill_card,
)


class SkillBankV4Tests(unittest.TestCase):
    def test_missing_signature_cache_starts_empty(self):
        with TemporaryDirectory() as directory:
            self.assertEqual(load_signatures(Path(directory) / "missing.jsonl"), {})

    def test_skill_id_is_program_generated_and_stable(self):
        group = {"intent":"package_recognition", "primitive_type":"pin_layout", "primitive_value":"vertical linear"}
        self.assertEqual(stable_skill_id(group), stable_skill_id(dict(group)))
        self.assertTrue(stable_skill_id(group).startswith("v4-pin-layout-vertical-linear-"))

    def test_primitive_rows_expand_signature_dimensions(self):
        sample = type("Sample", (), {"sample_id":"p1", "question":"Which package is shown?"})()
        signatures = {"p1": {"package_shape":"D-shaped", "pin_count":"3", "pin_layout":"vertical linear", "orientation":"vertical", "component_form_factor":"through-hole", "salient_features":["notch"]}}
        rows = build_primitive_rows([sample], signatures)
        self.assertIn(("pin_layout", "vertical linear"), {(row["primitive_type"], row["primitive_value"]) for row in rows})
        self.assertTrue(all(row["subcluster"] for row in rows))

    def test_v41_rows_include_new_skill_dimensions_and_explode_salient_features(self):
        sample = type("Sample", (), {"sample_id":"p1", "question":"What is this used for?"})()
        signatures = {"p1": {
            "package_shape":"rectangular", "pin_count":"3", "component_form_factor":"through-hole",
            "salient_features":["notch", "heat sink"],
            "relational_structure":"left-right symmetry", "routing_pattern":"differential pair",
            "target_concept":"power transistor", "target_application":"switching regulator",
        }}

        rows = build_primitive_rows([sample], signatures)
        dimensions = {(row["primitive_type"], row["primitive_value"]) for row in rows}

        self.assertIn(("salient_feature", "notch"), dimensions)
        self.assertIn(("relational_structure", "left-right symmetry"), dimensions)
        self.assertIn(("routing_pattern", "differential pair"), dimensions)
        self.assertIn(("component_identity", "power transistor"), dimensions)
        self.assertIn(("application_mapping", "switching regulator"), dimensions)

    def test_deduplication_keeps_one_generalized_procedure(self):
        rows = [
            {"skill_id":"s1", "metadata":{"primitive_type":"pin_layout", "visual_operation":"count and compare pins", "intermediate_concept":"three-pin linear layout"}},
            {"skill_id":"s2", "metadata":{"primitive_type":"pin_layout", "visual_operation":"count and compare pins", "intermediate_concept":"three-pin linear layout"}},
        ]
        self.assertEqual([row["skill_id"] for row in deduplicate_skill_rows(rows)], ["s1"])

    def test_rejects_single_case_summary(self):
        card = SkillCardV4("s", "pin_layout", ["p1"], ["n1", "n2"], ["c1"], 1.0, 1.0, 1.0)
        self.assertFalse(validate_skill_card(card).accepted)

    def test_accepts_multi_case_validated_skill(self):
        card = SkillCardV4("s", "pin_layout", ["p1","p2","p3"], ["n1","n2"], ["c1","c2"], 0.8, 0.8, 0.7)
        self.assertTrue(validate_skill_card(card).accepted)

    def test_question_intent_partition_is_explicit(self):
        self.assertEqual(partition_question_intent("How are the pins arranged?"), "pin_layout")
        self.assertEqual(partition_question_intent("What application is this package used for?"), "application_function")
        self.assertEqual(partition_question_intent("Which routing trace is incorrect?"), "routing")
        self.assertEqual(partition_question_intent("Which left-right relation is symmetrical?"), "relational_structure")

    def test_induction_group_requires_cross_subcluster_positives_and_negatives(self):
        rows = [
            {"sample_id":"p1","intent":"pin_layout","primitive_type":"pin_layout","primitive_value":"vertical","subcluster":"rect-3"},
            {"sample_id":"p2","intent":"pin_layout","primitive_type":"pin_layout","primitive_value":"vertical","subcluster":"d-3"},
            {"sample_id":"p3","intent":"pin_layout","primitive_type":"pin_layout","primitive_value":"vertical","subcluster":"rect-5"},
            {"sample_id":"n1","intent":"pin_layout","primitive_type":"pin_layout","primitive_value":"triangular","subcluster":"circle-3"},
            {"sample_id":"n2","intent":"pin_layout","primitive_type":"pin_layout","primitive_value":"horizontal","subcluster":"rect-3"},
        ]
        groups = build_induction_groups(rows)
        self.assertEqual(groups[0]["positive_ids"], ["p1","p2","p3"])
        self.assertEqual(set(groups[0]["hard_negative_ids"]), {"n1","n2"})

    def test_builder_keeps_only_heldout_validated_cards(self):
        group = {"intent":"pin_layout","primitive_type":"pin_layout","primitive_value":"vertical","positive_ids":["p1","p2","p3"],"hard_negative_ids":["n1","n2"],"positive_subclusters":["a","b"]}
        def induce(value):
            return {"skill_id":"s1","visual_operation":"detect vertical pin layout"}
        def validate(card, value):
            return {"positive_pass_rate":0.8,"negative_reject_rate":0.8,"option_mapping_accuracy":0.7}
        bank = build_validated_skill_bank([group], induce=induce, validate=validate)
        self.assertEqual(bank["version"], "v4.1")
        self.assertEqual([row["skill_id"] for row in bank["skills"]], ["s1"])
