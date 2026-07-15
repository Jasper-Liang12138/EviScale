import unittest

from pcb_aha.vlm_client import JsonResponseError, StructuredVLMClient, parse_strict_json


class StrictJsonTests(unittest.TestCase):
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

    def test_compact_retry_replaces_extra_text_response(self):
        responses = iter([
            {"text":"{\"gate_results\":[]}\n{\"gate_results\":[{}]}", "finish_reason":"stop"},
            {"text":"{\"gate_results\":[]}", "finish_reason":"stop"},
        ])
        client = StructuredVLMClient(lambda **kwargs: next(responses))
        result = client.generate_json(prompt="gate", repair_prompt="compact gate", system="x", image_paths=[], max_tokens=10, required_keys={"gate_results"})
        self.assertTrue(result.retried)
        stats = client.call_stats()
        self.assertEqual(stats["logical_calls"], 1)
        self.assertEqual(stats["http_attempts"], 2)
        self.assertEqual(stats["http_successes"], 2)
        self.assertEqual(stats["compact_retries"], 1)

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
