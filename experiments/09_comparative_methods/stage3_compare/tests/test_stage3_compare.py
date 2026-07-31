import json
import os
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

COMMON_DIR = Path(__file__).resolve().parents[2] / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

from stage3_common import allowed_answers, candidate_digest, parse_json_object, validate_prediction
from stage3_agents import run_chateval, run_reconcile
from analyze_stage3_compare import exact_mcnemar, summarize_rows
from prepare_stage3_inputs import _contains_forbidden
from run_stage3_arm import CCEARunner, _seed
from jinbin_common_client import OpenRouterClient


class FakeClient:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def chat(self, messages, temperature=0.2, max_tokens=600):
        self.calls += 1
        return self.outputs.pop(0) if self.outputs else '{"final_answer":"B"}'


def record():
    return {
        "sample_id": "s1",
        "image_path": "/tmp/example.png",
        "question": "Which option?",
        "options": [["A", "one"], ["B", "two"], ["C", "three"], ["D", "four"], ["E", "none"]],
        "candidate_cards": {
            "baseline": {"source": "baseline", "locked_answer": "A", "observations": [], "claims": []},
            "raw": {"source": "raw", "locked_answer": "B", "observations": [], "claims": []},
            "skill": {"source": "skill", "locked_answer": "B", "observations": [], "claims": []},
        },
        "allowed_answers": ["A", "B"],
    }


class Stage3CompareTests(unittest.TestCase):
    def test_gpt_client_filters_parameters_and_reads_reasoning(self):
        payloads = []
        def transport(payload):
            payloads.append(payload)
            return {
                "choices": [{"message": {"content": None, "reasoning": "reasoning output"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14, "cost": 0.001},
                "provider": "OpenAI",
            }
        client = OpenRouterClient(model="openai/gpt-5-nano", transport=transport)
        self.assertEqual(client.chat([], temperature=0.4, max_tokens=20), "reasoning output")
        self.assertNotIn("temperature", payloads[0])
        self.assertEqual(payloads[0]["reasoning"], {"effort": "low"})
        self.assertEqual(client.stats()["cost_usd"], 0.001)

    def test_client_can_force_provider_order(self):
        payloads = []
        def transport(payload):
            payloads.append(payload)
            return {"choices": [{"message": {"content": "ok"}}], "usage": {}}
        previous = os.environ.get("OPENROUTER_PROVIDER_ORDER")
        os.environ["OPENROUTER_PROVIDER_ORDER"] = "Google AI Studio"
        try:
            OpenRouterClient(model="google/gemini-2.5-flash-lite", transport=transport).chat([])
        finally:
            if previous is None:
                os.environ.pop("OPENROUTER_PROVIDER_ORDER", None)
            else:
                os.environ["OPENROUTER_PROVIDER_ORDER"] = previous
        self.assertEqual(payloads[0]["provider"], {"order": ["Google AI Studio"], "allow_fallbacks": False})

    def test_model_sweep_builds_ten_parallel_jobs(self):
        from run_stage3_model_sweep import MODELS, build_jobs
        jobs = build_jobs(
            root=Path("/stage3"), output=Path("/runs"), phase="full",
            python_bin="python", proxy_url="http://127.0.0.1:17897",
        )
        self.assertEqual(len(MODELS), 5)
        self.assertEqual(len(jobs), 10)
        self.assertEqual({job.arm for job in jobs}, {"chateval", "reconcile"})
        self.assertEqual({job.model for job in jobs}, set(MODELS))
        self.assertEqual(len({job.output for job in jobs}), 10)
        for job in jobs:
            self.assertIn("/stage3/stage3_inputs/run1.jsonl", job.command)
            if job.model in {"openai/gpt-5-nano", "google/gemini-2.5-flash-lite"}:
                self.assertEqual(job.env["HTTPS_PROXY"], "http://127.0.0.1:17897")
            else:
                self.assertNotIn("HTTPS_PROXY", job.env)
        gemini = next(job for job in jobs if job.model == "google/gemini-2.5-flash-lite")
        self.assertEqual(gemini.env["OPENROUTER_PROVIDER_ORDER"], "Google AI Studio")

    def test_candidate_digest_is_canonical(self):
        cards = record()["candidate_cards"]
        reordered = {"skill": cards["skill"], "raw": cards["raw"], "baseline": cards["baseline"]}
        self.assertEqual(candidate_digest(cards), candidate_digest(reordered))

    def test_candidate_lock_rejects_new_answer(self):
        self.assertEqual(validate_prediction("B", ["A", "B"]), "B")
        with self.assertRaises(ValueError):
            validate_prediction("C", ["A", "B"])

    def test_candidate_lock_edges(self):
        cards = {
            "baseline": {"locked_answer": "E"},
            "raw": {"locked_answer": "E"},
            "skill": {"locked_answer": None},
        }
        self.assertEqual(allowed_answers(cards), ["E"])
        cards["raw"]["locked_answer"] = "B"
        self.assertEqual(allowed_answers(cards), ["B", "E"])

    def test_compact_json_parser(self):
        self.assertEqual(parse_json_object("```json\n{\"final_answer\":\"A\"}\n```"), {"final_answer": "A"})

    def test_gold_leakage_detector(self):
        self.assertEqual(_contains_forbidden({"question": "q", "candidate_cards": {}}), [])
        self.assertIn("gold_option_text", _contains_forbidden({"nested": {"gold_option_text": "secret"}}))

    def test_ccea_wrapper_calls_injected_adjudication_and_masks_gold(self):
        @dataclass(frozen=True)
        class Sample:
            sample_id: str
            answer: Optional[str]

        class Hypothesis:
            @staticmethod
            def from_payload(source, payload):
                return (source, payload)

        class Client:
            def __init__(self): self.stats = {"logical_calls": 0, "http_attempts": 0}
            def call_stats(self): return dict(self.stats)

        @dataclass
        class Decision:
            final_answer: str
            evidence_status: str
            forced_choice_used: bool

        runner = CCEARunner.__new__(CCEARunner)
        runner.samples = {"s1": Sample("s1", "A")}
        runner.client = Client()
        runner.config = object()
        runner._SourceHypothesis = Hypothesis
        called = []
        def adjudicate(client, sample, cards, config):
            called.append((sample, cards))
            self.assertIsNone(sample.answer)
            client.stats.update(logical_calls=3, http_attempts=4)
            return Decision("A", "RESOLVED_BY_EVIDENCE", False), {"audit": "ok"}
        runner._run = adjudicate
        rec = record(); rec["sample_id"] = "s1"; rec["allowed_answers"] = ["A", "B"]
        result = runner.run(rec)
        self.assertEqual(len(called), 1)
        self.assertEqual(result["prediction"], "A")
        self.assertEqual(result["logical_calls"], 3)
        self.assertEqual(result["api_attempts"], 4)

    def test_seed_resume_keeps_only_success_with_matching_digest(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); seed = root / "seed.jsonl"; out = root / "trace.jsonl"
            seed.write_text(
                json.dumps({"sample_id": "s1", "status": "ok", "candidate_digest": "d1"}) + "\n" +
                json.dumps({"sample_id": "s2", "status": "deferred_failure", "candidate_digest": "d2"}) + "\n",
                encoding="utf-8",
            )
            _seed(out, seed, {"s1": {"candidate_digest": "d1"}, "s2": {"candidate_digest": "d2"}})
            rows = [json.loads(x) for x in out.read_text().splitlines()]
            self.assertEqual([r["sample_id"] for r in rows], ["s1"])

    def test_chateval_uses_ten_logical_calls(self):
        client = FakeClient(["analysis"] * 9 + ['{"final_answer":"B","selected_candidate_sources":["raw"],"evidence_summary":"x","rejected_candidates":{}}'])
        result = run_chateval(client, record(), image_loader=lambda _: {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}})
        self.assertEqual(client.calls, 10)
        self.assertEqual(result["prediction"], "B")
        self.assertEqual(result["logical_calls"], 10)

    def test_reconcile_uses_ten_logical_calls(self):
        client = FakeClient(["analysis"] * 9 + ['{"final_answer":"A","confidence":0.8,"reason":"x","dissent":[]}'])
        result = run_reconcile(client, record(), image_loader=lambda _: {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}})
        self.assertEqual(client.calls, 10)
        self.assertEqual(result["prediction"], "A")
        self.assertEqual(result["logical_calls"], 10)

    def test_summary_and_mcnemar(self):
        rows = [
            {"sample_id": "s1", "gold": "A", "prediction": "A", "status": "ok", "latency_s": 2.0, "logical_calls": 4},
            {"sample_id": "s2", "gold": "B", "prediction": "A", "status": "ok", "latency_s": 4.0, "logical_calls": 4},
        ]
        summary = summarize_rows(rows, oracle={"s1": True, "s2": True})
        self.assertEqual(summary["accuracy"], 0.5)
        self.assertEqual(summary["mean_latency_s"], 3.0)
        self.assertEqual(summary["candidate_oracle_gap"], 0.5)
        self.assertAlmostEqual(exact_mcnemar(1, 0), 1.0)


if __name__ == "__main__":
    unittest.main()
