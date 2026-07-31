import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from eviscale.vlm_client import (
    JsonResponseError,
    OpenRouterVLM,
    ProviderResponseError,
    StructuredVLMClient,
    parse_strict_json,
)


class StrictJsonTests(unittest.TestCase):
    def test_forwards_json_schema_to_transport(self):
        seen = {}

        def request(**kwargs):
            seen.update(kwargs)
            return {"text": "{\"verification\":[]}", "finish_reason": "stop"}

        schema = {"type": "object", "properties": {"verification": {"type": "array"}}}
        client = StructuredVLMClient(request)

        client.generate_json(
            prompt="verify",
            repair_prompt=None,
            system="x",
            image_paths=[],
            max_tokens=10,
            required_keys={"verification"},
            response_schema=schema,
        )

        self.assertEqual(seen["response_schema"], schema)

    def test_openrouter_uses_strict_json_schema_response_format(self):
        schema = {"type": "object", "properties": {"verification": {"type": "array"}}}
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "choices": [{
                "message": {"content": "{\"verification\":[]}"},
                "finish_reason": "stop",
            }],
            "usage": {},
        }
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test"}, clear=False):
            client = OpenRouterVLM(model="model", image_root=Path("."))
        with patch("requests.post", return_value=response) as post:
            client._request(
                prompt="verify",
                system="x",
                image_paths=[],
                max_tokens=10,
                response_schema=schema,
            )

        body = post.call_args.kwargs["json"]
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertTrue(body["response_format"]["json_schema"]["strict"])
        self.assertEqual(body["response_format"]["json_schema"]["schema"], schema)
        self.assertTrue(body["provider"]["require_parameters"])

    def test_openrouter_reports_http_200_provider_error_envelope(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "error": {"code": 400, "message": "seed is not supported"}
        }
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test"}, clear=False):
            client = OpenRouterVLM(model="model", image_root=Path("."))
        with patch("requests.post", return_value=response):
            with self.assertRaisesRegex(
                ProviderResponseError,
                "OpenRouter 400: seed is not supported",
            ):
                client._request(
                    prompt="verify",
                    system="x",
                    image_paths=[],
                    max_tokens=10,
                )

    def test_retries_transient_network_failure(self):
        responses = iter([ConnectionError("TLS EOF"), {"text":"{\"gate_results\":[]}", "finish_reason":"stop"}])

        def request(**kwargs):
            response = next(responses)
            if isinstance(response, Exception):
                raise response
            return response

        client = StructuredVLMClient(request, max_network_attempts=2, sleep=lambda _: None)
        result = client.generate_json(
            prompt="gate", repair_prompt=None, system="x", image_paths=[], max_tokens=10,
            required_keys={"gate_results"},
        )

        self.assertEqual(result.payload, {"gate_results": []})
        self.assertEqual(result.diagnostics["network_retry_count"], 1)
        self.assertEqual(
            client.call_stats(),
            {
                "logical_calls": 1,
                "http_attempts": 2,
                "http_successes": 1,
                "http_failures": 1,
                "network_retries": 1,
                "compact_retries": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "reported_cost": 0.0,
            },
        )

    def test_accepts_identical_concatenated_json_objects(self):
        payload = parse_strict_json(
            '{"verification":[]}\n{"verification":[]}',
            required_keys={"verification"},
        )
        self.assertEqual(payload, {"verification": []})

    def test_accepts_valid_json_with_non_json_trailing_text(self):
        payload = parse_strict_json(
            '{"verification":[]}\nFormat complete.',
            required_keys={"verification"},
        )
        self.assertEqual(payload, {"verification": []})

    def test_rejects_conflicting_concatenated_json_objects(self):
        with self.assertRaises(JsonResponseError):
            parse_strict_json(
                '{"verification":[]}\n{"verification":[{"id":"AO1"}]}',
                required_keys={"verification"},
            )

    def test_rejects_nested_object_recovery(self):
        with self.assertRaises(JsonResponseError):
            parse_strict_json('{"arguments":[{"id":"ARG1"}', required_keys={"arguments", "alignments"})

    def test_requires_top_level_keys(self):
        with self.assertRaises(JsonResponseError):
            parse_strict_json('{"id":"ARG1"}', required_keys={"arguments", "alignments"})

    def test_accepts_complete_top_level_json(self):
        payload = parse_strict_json('{"arguments":[],"alignments":{}}', required_keys={"arguments", "alignments"})
        self.assertEqual(payload["arguments"], [])

    def test_only_truncation_style_failure_uses_expanded_retry_budget(self):
        seen = []

        def request(**kwargs):
            seen.append(kwargs["max_tokens"])
            if len(seen) == 1:
                return {"text":"{\"gate_results\":", "finish_reason":"length"}
            return {"text":"{\"gate_results\":[]}", "finish_reason":"stop"}

        client = StructuredVLMClient(request)
        result = client.generate_json(
            prompt="gate",
            repair_prompt="compact gate",
            system="x",
            image_paths=[],
            max_tokens=400,
            retry_max_tokens=1200,
            required_keys={"gate_results"},
        )
        self.assertTrue(result.retried)
        self.assertEqual(seen, [400, 1200])

    def test_non_truncated_malformed_json_does_not_retry(self):
        client = StructuredVLMClient(lambda **kwargs: {
            "text":"{\"gate_results\":[]}\n{\"gate_results\":[{}]}",
            "finish_reason":"stop",
        })
        with self.assertRaises(JsonResponseError):
            client.generate_json(
                prompt="gate", repair_prompt="compact gate", system="x",
                image_paths=[], max_tokens=400, retry_max_tokens=1200,
                required_keys={"gate_results"},
            )
        self.assertEqual(client.call_stats()["http_attempts"], 1)

    def test_stats_are_thread_safe(self):
        client = StructuredVLMClient(
            lambda **kwargs: {"text": "{\"ok\":true}", "finish_reason": "stop"},
            max_inflight=4,
        )
        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(
                lambda _: client.generate_json(
                    prompt="x", system="x", image_paths=[], max_tokens=10,
                    required_keys={"ok"},
                ),
                range(40),
            ))
        stats = client.call_stats()
        self.assertEqual(stats["logical_calls"], 40)
        self.assertEqual(stats["http_attempts"], 40)
        self.assertEqual(stats["http_successes"], 40)

    def test_aggregates_provider_usage_across_requests(self):
        responses = iter([
            {
                "text": "{\"verification\":[]}",
                "finish_reason": "stop",
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 30,
                    "total_tokens": 150,
                    "cost": 0.0012,
                },
            },
            {
                "text": "{\"verification\":[]}",
                "finish_reason": "stop",
                "usage": {
                    "prompt_tokens": 80,
                    "completion_tokens": 20,
                    "total_tokens": 100,
                    "cost": 0.0008,
                },
            },
        ])
        client = StructuredVLMClient(lambda **kwargs: next(responses))

        for _ in range(2):
            client.generate_json(
                prompt="verify",
                repair_prompt=None,
                system="x",
                image_paths=[],
                max_tokens=10,
                required_keys={"verification"},
            )

        stats = client.call_stats()
        self.assertEqual(stats["logical_calls"], 2)
        self.assertEqual(stats["http_attempts"], 2)
        self.assertEqual(stats["prompt_tokens"], 200)
        self.assertEqual(stats["completion_tokens"], 50)
        self.assertEqual(stats["total_tokens"], 250)
        self.assertAlmostEqual(stats["reported_cost"], 0.002)
