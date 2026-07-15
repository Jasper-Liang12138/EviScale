import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from pcb_aha.config import AHAConfig
from pcb_aha.pipeline import _ensure_signatures


class SkillV42PipelineTests(unittest.TestCase):
    def test_inference_signature_requires_relational_and_routing_fields(self):
        class Client:
            def __init__(self):
                self.required_keys = set()

            def json(self, **kwargs):
                self.required_keys = set(kwargs["required_keys"])
                return SimpleNamespace(payload={key: "unknown" for key in self.required_keys})

        sample = SimpleNamespace(
            sample_id="x",
            question="Which routing is correct?",
            options=[["A", "left"], ["B", "right"]],
            image_path="x.png",
        )
        client = Client()
        signatures = {}
        with TemporaryDirectory() as directory:
            _ensure_signatures(
                [sample],
                signatures,
                client,
                AHAConfig(),
                cache_path=Path(directory) / "signatures.jsonl",
            )

        self.assertIn("relational_structure", client.required_keys)
        self.assertIn("routing_pattern", client.required_keys)
        self.assertNotIn("target_concept", client.required_keys)
        self.assertNotIn("target_application", client.required_keys)


if __name__ == "__main__":
    unittest.main()
