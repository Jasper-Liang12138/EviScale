import unittest
from pathlib import Path

from eviscale.contracts import AnswerOption, AnswerValue, SkillBankArtifact, SourceHypothesis
from skill_builders.base import BuildContext
from skill_builders.registry import get_builder, register_builder


ROOT = Path(__file__).resolve().parents[1]


class ArchitectureTests(unittest.TestCase):
    def test_source_hypothesis_serializes_only_locked_answer(self):
        answer = AnswerValue.for_option(AnswerOption("B", "beta"))
        payload = SourceHypothesis.from_payload(
            "baseline", {"locked_answer": answer.to_dict()}
        ).to_dict()

        self.assertEqual(payload["locked_answer"], answer.to_dict())
        self.assertNotIn("answer", payload)

    def test_skill_bank_artifact_rejects_legacy_untyped_payload(self):
        with self.assertRaises(ValueError):
            SkillBankArtifact.from_payload({"version": "v4.2", "skills": []})

    def test_core_never_imports_task_specific_builder(self):
        core_source = "\n".join(
            path.read_text(encoding="utf-8")
            for path in sorted((ROOT / "eviscale").rglob("*.py"))
        )

        self.assertNotIn("skill_builders.task2", core_source)

    def test_builder_registry_accepts_new_task_plugin(self):
        class DummyBuilder:
            builder_id = "test.fake"
            builder_version = "1"
            task = "test"

            def build(self, context: BuildContext):
                return context.config

        register_builder(DummyBuilder())

        self.assertEqual(get_builder("test.fake").build(BuildContext(ROOT, {"ok": True})), {"ok": True})

    def test_new_source_contains_no_legacy_framework_name(self):
        source_roots = [ROOT / "eviscale", ROOT / "skill_builders", ROOT / "scripts"]
        offenders = []
        for source_root in source_roots:
            for path in source_root.rglob("*.py"):
                text = path.read_text(encoding="utf-8").lower()
                if "cc" + "ef" in text or "task2_" + "cc" + "ef" in text:
                    offenders.append(str(path.relative_to(ROOT)))

        self.assertEqual(offenders, [])

    def test_generic_core_contains_no_task2_reasoning_rules(self):
        generic_paths = [
            ROOT / "eviscale" / "contracts.py",
            ROOT / "eviscale" / "ports.py",
            ROOT / "eviscale" / "retrieval.py",
            ROOT / "eviscale" / "prompting.py",
            ROOT / "eviscale" / "pipeline.py",
            ROOT / "eviscale" / "runtime.py",
            ROOT / "eviscale" / "reporting.py",
            *(ROOT / "eviscale" / "stages").glob("*.py"),
        ]
        forbidden = (
            "task2", "package_shape", "pin_count", "question_intent",
            "DECISION_PROGRAM", "VISUAL_PRIMITIVE", "e_gate", "A|B|C|D|E",
        )
        offenders = {
            token: [str(path.relative_to(ROOT)) for path in generic_paths if token in path.read_text(encoding="utf-8")]
            for token in forbidden
        }
        self.assertEqual({token: paths for token, paths in offenders.items() if paths}, {})


if __name__ == "__main__":
    unittest.main()
