import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from eviscale.adapters.task2 import Task2DatasetCodec, filter_samples, load_manifest
from eviscale.contracts import (
    AnswerMode,
    AnswerOption,
    AnswerValue,
    Modality,
    ProblemInstance,
    TaskCapabilities,
)


class Task2CodecTests(unittest.TestCase):
    def test_manifest_is_compiled_into_problem_instances(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "sample_id": "x",
                        "task": "task2",
                        "question_type": "choice",
                        "split": "val",
                        "question": "Which package?",
                        "options": [["A", "DIP"], ["B", "SOIC"]],
                        "answer": "B",
                        "image_path": "x.png",
                        "unused_legacy_field": "ignored",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            instances = load_manifest(path)

        instance = instances[0]
        self.assertIsInstance(instance, ProblemInstance)
        self.assertIsInstance(instance.options, tuple)
        self.assertTrue(all(isinstance(option, AnswerOption) for option in instance.options))
        self.assertEqual(tuple(option.option_id for option in instance.options), ("A", "B"))
        self.assertEqual(instance.gold_answer, AnswerValue.for_option(instance.options[1]))
        self.assertEqual(len(instance.media_assets), 1)
        self.assertEqual(instance.media_assets[0].modality, Modality.IMAGE)
        self.assertEqual(instance.media_assets[0].uri, "x.png")
        self.assertEqual(instance.task, "task2")
        self.assertEqual(instance.split, "val")
        self.assertEqual(instance.metadata, {"question_type": "choice"})

    def test_dataset_codec_load_delegates_to_manifest_loader(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "sample_id": "x",
                        "task": "task2",
                        "question_type": "choice",
                        "split": "val",
                        "question": "Which package?",
                        "options": [["A", "DIP"], ["B", "SOIC"]],
                        "answer": "B",
                        "image_path": "x.png",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            self.assertEqual(Task2DatasetCodec().load(path), load_manifest(path))

    def test_dump_emits_only_eviscale5_problem_schema(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            source.write_text(
                json.dumps(
                    {
                        "sample_id": "x",
                        "question": "Which package?",
                        "options": [["A", "DIP"], ["B", "SOIC"]],
                        "answer": "B",
                        "image_path": "x.png",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            instance = load_manifest(source)[0]
            destination = Path(directory) / "manifest.jsonl"
            Task2DatasetCodec().dump([instance], destination)
            payload = json.loads(destination.read_text(encoding="utf-8"))

        self.assertIn("gold_answer", payload)
        self.assertIn("media_assets", payload)
        self.assertIn("options", payload)
        self.assertIn("capabilities", payload)
        self.assertNotIn("answer", payload)
        self.assertNotIn("image_path", payload)

    def test_dumped_eviscale5_schema_round_trips(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            source.write_text(
                json.dumps(
                    {
                        "sample_id": "x",
                        "task": "task2",
                        "split": "val",
                        "question": "Which package?",
                        "options": [["A", "DIP"], ["B", "SOIC"]],
                        "answer": "B",
                        "image_path": "x.png",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            original = load_manifest(source)[0]
            destination = Path(directory) / "eviscale5.jsonl"
            Task2DatasetCodec().dump([original], destination)

            restored = Task2DatasetCodec().load(destination)[0]

        self.assertEqual(restored, original)

    def test_filter_samples_preserves_order_and_applies_limit_last(self):
        capabilities = TaskCapabilities(
            modalities=(Modality.TEXT, Modality.IMAGE),
            answer_mode=AnswerMode.MULTIPLE_CHOICE,
        )
        instances = [
            ProblemInstance(
                sample_id=sample_id,
                task=task,
                question=sample_id,
                capabilities=capabilities,
                split=split,
                metadata={"question_type": question_type},
            )
            for sample_id, task, split, question_type in (
                ("a", "task2", "train", "choice"),
                ("b", "task2", "val", "choice"),
                ("c", "task1", "val", "choice"),
                ("d", "task2", "val", "binary"),
                ("e", "task2", "val", "choice"),
            )
        ]

        filtered = filter_samples(
            instances,
            split="val",
            task="task2",
            question_type="choice",
            limit=1,
        )

        self.assertEqual([instance.sample_id for instance in filtered], ["b"])


if __name__ == "__main__":
    unittest.main()
