import unittest
from pathlib import Path

from pcb_aha.contracts import SkillBankArtifact, SourceHypothesis
from skill_builders.base import BuildContext
from skill_builders.registry import get_builder, register_builder


ROOT = Path(__file__).resolve().parents[1]


class ArchitectureTests(unittest.TestCase):
    def test_source_hypothesis_serializes_only_locked_answer(self):
        payload = SourceHypothesis.from_payload("baseline", {"answer": "B"}).to_dict()

        self.assertEqual(payload["locked_answer"], "B")
        self.assertNotIn("answer", payload)

    def test_skill_bank_artifact_rejects_legacy_untyped_payload(self):
        with self.assertRaises(ValueError):
            SkillBankArtifact.from_payload({"version": "v4.2", "skills": []})

    def test_core_never_imports_task_specific_builder(self):
        core_source = "\n".join(
            path.read_text(encoding="utf-8")
            for path in sorted((ROOT / "pcb_aha").rglob("*.py"))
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
        source_roots = [ROOT / "pcb_aha", ROOT / "skill_builders", ROOT / "scripts"]
        offenders = []
        for source_root in source_roots:
            for path in source_root.rglob("*.py"):
                text = path.read_text(encoding="utf-8").lower()
                if "cc" + "ef" in text or "task2_" + "cc" + "ef" in text:
                    offenders.append(str(path.relative_to(ROOT)))

        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
