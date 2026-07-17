import tempfile
import unittest
from pathlib import Path

from pcb_aha.adapters.registry import create_adapter
from pcb_aha.runtime import JsonArtifactWriter, MemoryExperienceStore, SkillBankStore
from pcb_aha.vlm_client import OpenRouterVLM


class RuntimeTests(unittest.TestCase):
    def test_registry_constructs_reference_and_task2_adapters(self):
        self.assertEqual(create_adapter("reference.text_qa").identity, "reference.text_qa")
        self.assertEqual(create_adapter("pcb_bench.task2").identity, "pcb_bench.task2")

    def test_openrouter_exposes_structured_client_port(self):
        self.assertTrue(callable(getattr(OpenRouterVLM, "generate_json", None)))

    def test_runtime_stores_and_writer_have_narrow_ports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bank_path = root / "bank.json"
            bank_path.write_text('{"skills":[{"skill_id":"s1"}]}', encoding="utf-8")
            self.assertEqual(MemoryExperienceStore(()).list_for(None), ())
            self.assertEqual(SkillBankStore(bank_path).list_for(None)[0]["skill_id"], "s1")
            writer = JsonArtifactWriter(root)
            writer.write_trace({"sample_id": "one"})
            writer.write_report({"completed": 1})
            self.assertTrue((root / "trace.jsonl").is_file())
            self.assertTrue((root / "report.json").is_file())


if __name__ == "__main__":
    unittest.main()
