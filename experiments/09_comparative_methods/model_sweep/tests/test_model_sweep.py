import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from methods import MoA, SelfRefine
from model_catalog import PENDING_MODELS, REQUESTED_MODELS, build_snapshot
from prepare_eval100 import prepare
from preflight_models import cost_estimate
from run_arm import write_report
from sweep_common import latest_by_sample, read_jsonl
from sweep_common import parse_answer
from usage_client import UsageAwareOpenRouterClient


PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")


class FakeTransport:
    def __init__(self, answers):
        self.answers = list(answers)
        self.payloads = []
        self.lock = threading.Lock()

    def __call__(self, payload):
        with self.lock:
            self.payloads.append(payload)
            answer = self.answers.pop(0)
        return {
            "id": "x", "model": payload["model"], "provider": "fake",
            "choices": [{"message": {"content": answer}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "cost": 0.001},
        }


def model_info(temperature=True):
    return {
        "pricing": {"prompt": "0.000001", "completion": "0.000002"},
        "supported_parameters": ["max_tokens"] + (["temperature"] if temperature else []),
    }


class SweepTests(unittest.TestCase):
    def _row(self, root):
        image = root / "x.png"; image.write_bytes(PNG)
        return {"sample_id": "s1", "question": "Which?", "options": [["A", "one"], ["B", "two"]], "image_path": str(image)}

    def test_moa_has_four_calls(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); transport = FakeTransport(["ANSWER: A"] * 4)
            client = UsageAwareOpenRouterClient("test/model", model_info(), root / "calls.jsonl", transport=transport)
            answer, _ = MoA(client).run(self._row(root))
            self.assertEqual(answer, "A")
            self.assertEqual(client.snapshot()["logical_calls"], 4)
            self.assertEqual(len(read_jsonl(root / "calls.jsonl")), 4)

    def test_self_refine_has_five_calls(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); transport = FakeTransport(["ANSWER: B"] * 5)
            client = UsageAwareOpenRouterClient("test/model", model_info(), root / "calls.jsonl", transport=transport)
            answer, _ = SelfRefine(client).run(self._row(root))
            self.assertEqual(answer, "B")
            self.assertEqual(client.snapshot()["logical_calls"], 5)

    def test_self_refine_uses_stage_specific_response_contracts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            transport = FakeTransport([
                "Initial evidence.\nANSWER: B",
                "The evidence supports the draft.",
                "Revised evidence.\nANSWER: B",
                "The revised evidence remains supported.",
                "Final evidence.\nANSWER: B",
            ])
            client = UsageAwareOpenRouterClient("test/model", model_info(), root / "calls.jsonl", transport=transport)
            SelfRefine(client).run(self._row(root))
            prompts = [payload["messages"][0]["content"][1]["text"] for payload in transport.payloads]
            for index in (1, 3):
                self.assertIn("Return critique only", prompts[index])
                self.assertNotIn("Answer with exactly one letter", prompts[index])
            for index in (2, 4):
                self.assertIn("revised explanation grounded in visual evidence", prompts[index])
                self.assertIn("End with ANSWER: <letter>", prompts[index])

    def test_watcher_uses_eval100_denominator(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            output = root / "qwen__qwen3-vl-8b-instruct" / "moa"
            output.mkdir(parents=True)
            (output / "trace.jsonl").write_text(json.dumps({
                "sample_id": "s1", "status": "ok", "correct": True,
                "usage": {"cost_usd": 0.01},
            }) + "\n")
            result = subprocess.run(
                [sys.executable, str(Path(__file__).parents[1] / "watch_model_sweep.py"), "--root", str(root)],
                check=True, capture_output=True, text=True,
            )
            self.assertIn("1/100", " ".join(result.stdout.split()))

    def test_gpt_payload_omits_unsupported_temperature_and_gold(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); transport = FakeTransport(["ANSWER: A"])
            info = model_info(False); info["supported_parameters"].append("reasoning")
            client = UsageAwareOpenRouterClient("openai/gpt-5-nano", info, root / "calls.jsonl", transport=transport)
            row = self._row(root)
            client.chat([{"role": "user", "content": "question only"}], 0.4, 10, sample_id="s1", stage="test")
            payload = transport.payloads[0]
            self.assertNotIn("temperature", payload)
            self.assertEqual(payload["reasoning"], {"effort": "low"})
            self.assertNotIn("gold", json.dumps(payload).lower())

    def test_provider_order_can_be_forced_by_environment(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); transport = FakeTransport(["ANSWER: A"])
            client = UsageAwareOpenRouterClient("google/gemini-2.5-flash-lite", model_info(), root / "calls.jsonl", transport=transport)
            previous = os.environ.get("OPENROUTER_PROVIDER_ORDER")
            os.environ["OPENROUTER_PROVIDER_ORDER"] = "Google AI Studio"
            try:
                client.chat([{"role": "user", "content": "question only"}], 0.4, 10, sample_id="s1", stage="test")
            finally:
                if previous is None:
                    os.environ.pop("OPENROUTER_PROVIDER_ORDER", None)
                else:
                    os.environ["OPENROUTER_PROVIDER_ORDER"] = previous
            payload = transport.payloads[0]
            self.assertEqual(payload["provider"], {"order": ["Google AI Studio"], "allow_fallbacks": False})

    def test_catalog_marks_internvl_pending(self):
        catalog = [{"id": model, "architecture": {"input_modalities": ["text", "image"]}, "pricing": {}, "supported_parameters": []} for model in REQUESTED_MODELS]
        snapshot = build_snapshot(catalog)
        status = {row["id"]: row["status"] for row in snapshot["models"]}
        self.assertTrue(all(status[model] == "available" for model in REQUESTED_MODELS))
        self.assertEqual(status[PENDING_MODELS[0]], "pending_unavailable")
        estimate = cost_estimate(snapshot)
        self.assertEqual(len(estimate["arms"]), 10)

    def test_prepare_physically_separates_gold(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); manifest = root / "manifest.jsonl"; image_root = root / "images"; image_root.mkdir()
            rows = []
            for index in range(171):
                rows.append({"sample_id": f"s{index}", "question": "q", "options": [["A", "a"]], "image_path": "x.png", "answer": "A"})
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
            prepare(manifest, image_root, root / "out", 170, 1)
            public = (root / "out/eval100.jsonl").read_text()
            self.assertNotIn("answer", public.lower())
            self.assertEqual(read_jsonl(root / "out/gold.jsonl")[0]["gold_answer"], "A")

    def test_report_counts_all_call_cost_including_old_attempts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "trace.jsonl").write_text(json.dumps({"sample_id": "s1", "status": "ok", "correct": True, "latency_s": 2, "usage": {}}) + "\n")
            calls = [
                {"sample_id": "s1", "status": "error", "http_attempts": 3, "cost_usd": 0.0},
                {"sample_id": "s1", "status": "ok", "http_attempts": 1, "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost_usd": 0.02},
            ]
            (root / "calls.jsonl").write_text("".join(json.dumps(row) + "\n" for row in calls))
            report = write_report(root, "moa", "m", 1)
            self.assertEqual(report["logical_calls_per_question"], 2)
            self.assertEqual(report["http_attempts_per_question"], 4)
            self.assertEqual(report["cost_usd"], 0.02)

    def test_latest_success_overrides_failure_for_resume(self):
        rows = [{"sample_id": "s", "status": "error"}, {"sample_id": "s", "status": "ok"}]
        self.assertEqual(latest_by_sample(rows)["s"]["status"], "ok")

    def test_parser_accepts_natural_final_phrase(self):
        self.assertEqual(parse_answer("After comparison, the best answer is C."), "C")
        self.assertEqual(parse_answer("The final answer is $\\boxed{D}$."), "D")


if __name__ == "__main__":
    unittest.main()
