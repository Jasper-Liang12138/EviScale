import unittest

from eviscale.adapters.task2.admission import Task2AdmissionPolicy
from eviscale.adapters.task2 import Task2Adapter
from eviscale.config import EviScaleConfig
from eviscale.contracts import (
    AnswerValue,
    AnswerMode,
    AnswerOption,
    InferenceInput,
    ExperienceRecord,
    MediaAsset,
    Modality,
    TaskCapabilities,
)


class FakeClient:
    def generate_json(self, **kwargs):
        return {
            "gate_results": [{
                "skill_id": "decision",
                "gate_decision": "APPLICABLE",
                "failure_boundary_status": "CLEAR",
                "visual_pattern_match": "yes",
                "matched_visual_fields": ["pin_count"],
                "missing_required_fields": [],
                "violated_failure_boundaries": [],
                "question_relevance": "yes",
                "required_evidence_present": "yes",
                "option_mapping_possible": "yes",
                "gate_reason": "matches",
            }]
        }


class Task2RuntimeAdmissionTests(unittest.TestCase):
    def test_skill_hypothesis_contract_requires_traceable_skill_use_and_one_repair(self):
        adapter = Task2Adapter()
        self.assertIn("skill_uses", adapter.hypothesis_required_keys("skill"))
        self.assertTrue(adapter.should_repair_hypothesis("skill"))
        self.assertFalse(adapter.should_repair_hypothesis("baseline"))

    def test_skill_gate_is_adapter_owned_and_returns_only_admitted_cards(self):
        query = InferenceInput(
            sample_id="sample",
            task="task2",
            question="Which package type?",
            capabilities=TaskCapabilities(
                modalities=(Modality.TEXT, Modality.IMAGE),
                answer_mode=AnswerMode.MULTIPLE_CHOICE,
            ),
            media_assets=(MediaAsset("image", Modality.IMAGE, "current.png"),),
            options=tuple(AnswerOption(letter, text) for letter, text in (
                ("A", "SOIC"), ("B", "DIP"), ("C", "TO-92"), ("D", "SOT-23"), ("E", "None"),
            )),
            metadata={"visual_signature": {"pin_count": "3"}},
        )
        policy = Task2AdmissionPolicy()
        policy.bind_runtime(FakeClient(), EviScaleConfig())
        result = policy.admit_skills(query, [{
            "skill_id": "decision",
            "question_intent": "component_family",
            "visual_dimensions": ["pin_count"],
            "required_visual_fields": ["pin_count"],
            "applicability_conditions": ["Pin count is visible."],
            "procedure": ["Count pins in the current image."],
            "failure_boundaries": ["Pins are obscured."],
            "support_sample_ids": ["s1", "s2"],
        }])
        self.assertEqual([row["skill_id"] for row in result["admitted"]], ["decision"])
        self.assertNotIn("rejected", result)

    def test_raw_fallback_returns_current_only_mode_without_history(self):
        current = InferenceInput(
            sample_id="current",
            task="task2",
            question="Which package?",
            capabilities=TaskCapabilities(
                modalities=(Modality.TEXT, Modality.IMAGE),
                answer_mode=AnswerMode.MULTIPLE_CHOICE,
            ),
            media_assets=(MediaAsset("current-image", Modality.IMAGE, "current.png"),),
            options=(AnswerOption("A", "SOIC"), AnswerOption("B", "DIP")),
            metadata={"visual_signature": {"pin_count": "8"}},
        )
        historical_query = InferenceInput(
            sample_id="history",
            task="task2",
            question="Historical question",
            capabilities=current.capabilities,
            media_assets=(MediaAsset("history-image", Modality.IMAGE, "history.png"),),
            options=current.options,
            metadata={"visual_signature": {"pin_count": "8"}},
        )
        experience = ExperienceRecord(
            "history",
            historical_query,
            AnswerValue.for_option(current.options[1]),
        )

        class RawClient:
            def generate_json(self, **kwargs):
                return {
                    "same_question_intent": "no",
                    "same_visual_pattern": "yes",
                    "same_option_semantics": "partial",
                    "transfer_decision": "fallback",
                    "reason": "intent mismatch",
                }

        policy = Task2AdmissionPolicy()
        policy.bind_runtime(RawClient(), EviScaleConfig())
        result = policy.admit_raw(current, [experience])
        self.assertEqual(result["admitted"], [])
        self.assertEqual(result["diagnostics"]["raw_mode"], "CURRENT_ONLY")
        self.assertEqual(result["diagnostics"]["audited_count"], 1)
        self.assertFalse(result["audits"]["candidates"][0]["eligible"])


if __name__ == "__main__":
    unittest.main()
