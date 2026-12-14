import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from eviscale.adapters.task2 import Task2Adapter, filter_samples, load_manifest
from eviscale.contracts import (
    AnswerMode,
    AnswerValue,
    Modality,
    ProblemInstance,
)
from eviscale.ports import validate_task_adapter


class Task2AdapterTests(unittest.TestCase):
    def setUp(self):
        self.adapter = Task2Adapter()

    def test_adapter_composes_task2_policies(self):
        validate_task_adapter(self.adapter)
        self.assertEqual(self.adapter.identity, "pcb_bench.task2")
        self.assertEqual(
            self.adapter.capabilities.modalities,
            (Modality.TEXT, Modality.IMAGE),
        )
        self.assertEqual(
            self.adapter.capabilities.answer_mode,
            AnswerMode.MULTIPLE_CHOICE,
        )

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

        instance = instances[0]
        self.assertIsInstance(instance, ProblemInstance)
        self.assertEqual(tuple(option.option_id for option in instance.options), ("A", "B"))
        self.assertEqual(instance.gold_answer, AnswerValue.for_option(instance.options[1]))
        self.assertEqual(instance.media_assets[0].uri, "x.png")
        self.assertEqual(instance.task, "task2")
        self.assertEqual(instance.split, "val")
        self.assertEqual(instance.metadata["question_type"], "choice")
        self.assertEqual(filter_samples(instances, split="val"), instances)

    def test_dump_emits_only_eviscale5_problem_schema(self):
        instance = self.adapter.to_problem({
            "sample_id": "x",
            "question": "Which package?",
            "options": [["A", "DIP"], ["B", "SOIC"]],
            "answer": "B",
            "image_path": "x.png",
        })
        with TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.jsonl"
            self.adapter.dataset_codec.dump([instance], path)
            payload = json.loads(path.read_text(encoding="utf-8"))

        self.assertIn("gold_answer", payload)
        self.assertIn("media_assets", payload)
        self.assertNotIn("answer", payload)
        self.assertNotIn("image_path", payload)

    def test_format_and_parse_use_typed_answers(self):
        query = self.adapter.to_problem({
            "sample_id": "x",
            "question": "Which package?",
            "options": [["A", "DIP"], ["B", "SOIC"], ["E", "None"]],
            "image_path": "x.png",
        }).to_inference_input()

        formatted = self.adapter.format_input(query)
        answer = self.adapter.parse_answer({"answer": " b "}, query)

        self.assertEqual(formatted["question"], "Which package?")
        self.assertEqual(formatted["options"], (("A", "DIP"), ("B", "SOIC"), ("E", "None")))
        self.assertEqual(formatted["media_paths"], ("x.png",))
        self.assertEqual(answer, AnswerValue.for_option(query.options[1]))
        with self.assertRaises(ValueError):
            self.adapter.parse_answer({"answer": "Z"}, query)
        with self.assertRaises(ValueError):
            self.adapter.parse_answer({"answer": "E", "allow_e": False}, query)


if __name__ == "__main__":
    unittest.main()
