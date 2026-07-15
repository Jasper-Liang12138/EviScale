import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pcb_aha.adapters.task2 import filter_samples, load_manifest
from pcb_aha.contracts import ProblemInstance


class Task2AdapterTests(unittest.TestCase):
    def test_manifest_is_compiled_into_problem_instances(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.jsonl"
            path.write_text(json.dumps({
                "sample_id": "x",
                "task": "task2",
                "question_type": "choice",
                "split": "val",
                "question": "Which package?",
                "options": [["A", "DIP"], ["B", "SOIC"]],
                "answer": "B",
                "image_path": "x.png",
                "unused_legacy_field": "ignored",
            }) + "\n", encoding="utf-8")

            instances = load_manifest(path)

        self.assertIsInstance(instances[0], ProblemInstance)
        self.assertEqual(instances[0].answer, "B")
        self.assertEqual(filter_samples(instances, split="val"), instances)


if __name__ == "__main__":
    unittest.main()
