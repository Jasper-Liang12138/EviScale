import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from pcb_aha.contracts import (
    BundleStatus,
    CCEADecision,
    ClauseStatus,
    DecisionStatus,
)

from experiments.task2_arbitration_evidence_space_v42.metrics import (
    AblationCase,
    CandidateVerdict,
)
from experiments.task2_arbitration_evidence_space_v42 import run_ablation
from experiments.task2_arbitration_evidence_space_v42.tests.test_private_replay import (
    trace_row,
)


class NoNetworkClient:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def call_stats(self):
        return {"logical_calls": 0, "http_attempts": 0}


class CountingClient:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.logical_calls = 0
        self.http_attempts = 0

    def add_calls(self, logical_calls, http_attempts):
        self.logical_calls += logical_calls
        self.http_attempts += http_attempts

    def call_stats(self):
        return {
            "logical_calls": self.logical_calls,
            "http_attempts": self.http_attempts,
        }


def private_result(client, sample, row, config, source_trace_digest):
    candidates = tuple(
        (source, card["locked_answer"])
        for source, card in row["hypotheses"].items()
        if card["locked_answer"] and not card.get("abstain")
    )
    verdicts = tuple(
        CandidateVerdict(
            source,
            answer,
            BundleStatus.FULL if answer == "A" else BundleStatus.INVALID,
            ClauseStatus.SUPPORTS if answer == "A" else ClauseStatus.NEI,
        )
        for source, answer in candidates
    )
    decision = CCEADecision(
        DecisionStatus.RESOLVED_BY_EVIDENCE,
        "A",
        DecisionStatus.RESOLVED_BY_EVIDENCE,
    )
    case = AblationCase(
        sample.sample_id,
        str(sample.answer),
        "A",
        run_ablation.QueryPolarity.SELECT_TRUE,
        candidates,
        verdicts,
    )
    return decision, {
        "sample_id": sample.sample_id,
        "source_trace_digest": source_trace_digest,
        "lanes": [],
        "decision": asdict(decision),
        "case": asdict(case),
    }, case


class RunAblationCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = self.root / "manifest.jsonl"
        self.trace = self.root / "source.jsonl"
        self.out = self.root / "out"
        manifest_rows = [
            {
                "sample_id": "s1", "split": "val", "task": "task2",
                "question_type": "choice", "question": "Which proposition?",
                "options": [[letter, f"Option {letter} proposition"] for letter in "ABCDE"],
                "answer": "A", "image_path": "s1.png",
            },
            {
                "sample_id": "s2", "split": "test", "task": "task2",
                "question_type": "choice", "question": "Which proposition?",
                "options": [[letter, f"Option {letter} proposition"] for letter in "ABCDE"],
                "answer": "A", "image_path": "s2.png",
            },
        ]
        self._write_jsonl(self.manifest, manifest_rows)
        self._write_jsonl(self.trace, [
            trace_row("s1", answers=("A", "A", None)),
            trace_row("s2", answers=("A", "A", None)),
        ])

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _write_jsonl(path, rows):
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )

    def _arguments(self, *extra):
        return [
            "--manifest", str(self.manifest),
            "--trace-in", str(self.trace),
            "--image-root", str(self.root),
            "--out-dir", str(self.out),
            "--limit", "2",
            *extra,
        ]

    def test_resume_skips_completed_retries_failure_and_writes_all_outputs(self):
        attempted = []

        def fail_second(client, sample, row, config, digest):
            attempted.append(sample.sample_id)
            if sample.sample_id == "s2":
                raise RuntimeError("temporary failure")
            return private_result(client, sample, row, config, digest)

        with patch.object(run_ablation, "OpenRouterVLM", NoNetworkClient), patch.object(
            run_ablation, "run_private_adjudication", side_effect=fail_second,
        ):
            first_status = run_ablation.main(self._arguments())

        self.assertEqual(first_status, 1)
        self.assertEqual(attempted, ["s1", "s2"])
        partial_rows = run_ablation.read_jsonl(
            self.out / "private_ablation" / "trace.jsonl"
        )
        self.assertEqual([row["sample_id"] for row in partial_rows], ["s1"])

        attempted.clear()
        with patch.object(run_ablation, "OpenRouterVLM", NoNetworkClient), patch.object(
            run_ablation, "run_private_adjudication", side_effect=private_result,
        ) as replay:
            second_status = run_ablation.main(self._arguments("--resume"))
            attempted.extend(call.args[1].sample_id for call in replay.call_args_list)

        self.assertEqual(second_status, 0)
        self.assertEqual(attempted, ["s2"])
        expected = {
            self.out / "shared_control" / "report.json",
            self.out / "private_ablation" / "report.json",
            self.out / "private_ablation" / "trace.jsonl",
            self.out / "private_ablation" / "report.partial.json",
            self.out / "comparison.json",
            self.out / "paired_case_table.jsonl",
            self.out / "source_trace_digest.json",
            self.out / "run_metadata.json",
            self.out / "failures.jsonl",
        }
        self.assertTrue(all(path.exists() for path in expected))
        for path in expected:
            if path.suffix == ".json":
                payload = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(json.loads(json.dumps(payload)), payload)
        metadata = json.loads((self.out / "run_metadata.json").read_text())
        self.assertEqual(metadata["aha_version"], "v4.2")
        self.assertEqual(metadata["ccea_version"], "v4.2")
        self.assertEqual(metadata["evidence_scope"], {
            "shared_control": "SHARED", "private_ablation": "PRIVATE",
        })
        self.assertIn("token_budgets", metadata)
        self.assertEqual(metadata["sample_ids"], ["s1", "s2"])
        self.assertNotIn("hypotheses", metadata)

    def test_resume_refuses_source_digest_mismatch_before_replay(self):
        def fail_second(client, sample, row, config, digest):
            if sample.sample_id == "s2":
                raise RuntimeError("temporary failure")
            return private_result(client, sample, row, config, digest)

        with patch.object(run_ablation, "OpenRouterVLM", NoNetworkClient), patch.object(
            run_ablation, "run_private_adjudication", side_effect=fail_second,
        ):
            self.assertEqual(run_ablation.main(self._arguments()), 1)

        rows = run_ablation.read_jsonl(self.trace)
        rows[1]["hypotheses"]["raw"]["locked_answer"] = "B"
        self._write_jsonl(self.trace, rows)

        with patch.object(run_ablation, "OpenRouterVLM", NoNetworkClient), patch.object(
            run_ablation, "run_private_adjudication",
        ) as replay:
            with self.assertRaisesRegex(ValueError, "resume identity mismatch"):
                run_ablation.main(self._arguments("--resume"))
        replay.assert_not_called()

    def test_resume_refuses_model_manifest_and_sample_selection_changes(self):
        scenarios = ("model", "manifest", "sample_ids")
        for scenario in scenarios:
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                out = Path(directory) / "out"
                initial = [
                    "--manifest", str(self.manifest),
                    "--trace-in", str(self.trace),
                    "--image-root", str(self.root),
                    "--out-dir", str(out),
                    "--limit", "2",
                    "--sample-id", "s1",
                    "--model", "model-a",
                ]
                with patch.object(run_ablation, "OpenRouterVLM", NoNetworkClient), patch.object(
                    run_ablation, "run_private_adjudication", side_effect=private_result,
                ):
                    self.assertEqual(run_ablation.main(initial), 0)

                resumed = [*initial, "--resume"]
                if scenario == "model":
                    model_index = resumed.index("model-a")
                    resumed[model_index] = "model-b"
                elif scenario == "manifest":
                    rows = run_ablation.read_jsonl(self.manifest)
                    rows[0]["question"] = "Changed wording"
                    self._write_jsonl(self.manifest, rows)
                else:
                    sample_index = resumed.index("s1")
                    resumed[sample_index] = "s2"

                with patch.object(run_ablation, "OpenRouterVLM", NoNetworkClient), patch.object(
                    run_ablation, "run_private_adjudication",
                ) as replay:
                    with self.assertRaisesRegex(ValueError, "resume identity mismatch"):
                        run_ablation.main(resumed)
                replay.assert_not_called()

                if scenario == "manifest":
                    rows[0]["question"] = "Which proposition?"
                    self._write_jsonl(self.manifest, rows)

    def test_resume_accumulates_llm_calls_from_completed_and_retried_attempts(self):
        def counted_result(client, sample, row, config, digest):
            client.add_calls(2, 3)
            if sample.sample_id == "s2" and not getattr(client, "retrying", False):
                raise RuntimeError("temporary failure")
            return private_result(client, sample, row, config, digest)

        first_client = CountingClient()
        with patch.object(run_ablation, "OpenRouterVLM", return_value=first_client), patch.object(
            run_ablation, "run_private_adjudication", side_effect=counted_result,
        ):
            self.assertEqual(run_ablation.main(self._arguments()), 1)

        second_client = CountingClient()
        second_client.retrying = True
        with patch.object(run_ablation, "OpenRouterVLM", return_value=second_client), patch.object(
            run_ablation, "run_private_adjudication", side_effect=counted_result,
        ):
            self.assertEqual(run_ablation.main(self._arguments("--resume")), 0)

        report = json.loads(
            (self.out / "private_ablation" / "report.json").read_text()
        )
        metadata = json.loads((self.out / "run_metadata.json").read_text())
        self.assertEqual(report["llm_calls"]["logical_calls"], 6)
        self.assertEqual(report["llm_calls"]["http_attempts"], 9)
        self.assertEqual(metadata["llm_calls"], report["llm_calls"])

    def test_all_failure_run_writes_partial_and_withholds_final_comparison(self):
        with patch.object(run_ablation, "OpenRouterVLM", NoNetworkClient), patch.object(
            run_ablation,
            "run_private_adjudication",
            side_effect=RuntimeError("offline failure"),
        ):
            status = run_ablation.main(self._arguments())

        self.assertEqual(status, 1)
        partial = self.out / "private_ablation" / "report.partial.json"
        self.assertTrue(partial.exists())
        self.assertEqual(json.loads(partial.read_text())["total"], 0)
        self.assertFalse((self.out / "private_ablation" / "report.json").exists())
        self.assertFalse((self.out / "comparison.json").exists())
        self.assertFalse((self.out / "paired_case_table.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
