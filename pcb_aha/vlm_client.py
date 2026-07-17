from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional, Set


class JsonResponseError(ValueError):
    pass


class TruncatedResponseError(JsonResponseError):
    pass


def parse_strict_json(text: str, *, required_keys: Iterable[str] = ()) -> Dict[str, Any]:
    cleaned = str(text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1] if lines and lines[-1].strip() == "```" else lines[1:])
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        if exc.msg != "Extra data":
            raise JsonResponseError(f"invalid top-level JSON: {exc.msg}") from exc
        decoder = json.JSONDecoder()
        try:
            payload, offset = decoder.raw_decode(cleaned)
            remainder = cleaned[offset:].strip()
            while remainder:
                if remainder[0] not in "{[":
                    break
                duplicate, duplicate_offset = decoder.raw_decode(remainder)
                if duplicate != payload:
                    raise JsonResponseError("conflicting concatenated JSON objects")
                remainder = remainder[duplicate_offset:].strip()
        except (json.JSONDecodeError, JsonResponseError) as duplicate_error:
            message = str(duplicate_error) or "invalid trailing JSON"
            raise JsonResponseError(f"invalid top-level JSON: {message}") from exc
    if not isinstance(payload, dict):
        raise JsonResponseError("top-level JSON must be an object")
    missing = set(required_keys) - set(payload)
    if missing:
        raise JsonResponseError(f"missing top-level keys: {sorted(missing)}")
    return payload


@dataclass
class VLMResponse:
    text: str
    payload: Dict[str, Any]
    finish_reason: str = "stop"
    retried: bool = False
    diagnostics: Dict[str, Any] = field(default_factory=dict)


class StructuredVLMClient:
    """Small adapter that centralizes strict JSON and compact retries."""

    def __init__(
        self,
        request: Callable[..., Dict[str, Any]],
        *,
        max_network_attempts: int = 4,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._request = request
        self._max_network_attempts = max_network_attempts
        self._sleep = sleep
        self._stats: Dict[str, Any] = {
            "logical_calls": 0,
            "http_attempts": 0,
            "http_successes": 0,
            "http_failures": 0,
            "network_retries": 0,
            "compact_retries": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "reported_cost": 0.0,
        }

    def _record_usage(self, response: Dict[str, Any]) -> None:
        usage = response.get("usage") if isinstance(response, dict) else None
        if not isinstance(usage, dict):
            return
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            try:
                self._stats[key] += int(usage.get(key) or 0)
            except (TypeError, ValueError):
                continue
        try:
            self._stats["reported_cost"] += float(usage.get("cost") or 0.0)
        except (TypeError, ValueError):
            pass

    def call_stats(self) -> Dict[str, Any]:
        return dict(self._stats)

    @staticmethod
    def _is_retryable_network_error(error: Exception) -> bool:
        if isinstance(error, FileNotFoundError):
            return False
        status_code = getattr(getattr(error, "response", None), "status_code", None)
        if status_code is not None and 400 <= status_code < 500 and status_code not in {408, 429}:
            return False
        module = error.__class__.__module__
        return isinstance(error, (ConnectionError, TimeoutError)) or module.startswith(("requests", "urllib3", "ssl"))

    def _request_with_retry(self, **kwargs: Any) -> tuple[Dict[str, Any], int]:
        for attempt in range(self._max_network_attempts):
            self._stats["http_attempts"] += 1
            try:
                response = self._request(**kwargs)
            except Exception as error:
                self._stats["http_failures"] += 1
                if not self._is_retryable_network_error(error) or attempt + 1 == self._max_network_attempts:
                    raise
                self._stats["network_retries"] += 1
                self._sleep(float(2 ** attempt))
                continue
            self._stats["http_successes"] += 1
            self._record_usage(response)
            return response, attempt
        raise RuntimeError("network retry loop exhausted")

    def generate_json(
        self,
        *,
        prompt: str,
        system: str,
        image_paths: Iterable[str],
        max_tokens: int,
        required_keys: Set[str],
        repair_prompt: Optional[str] = None,
    ) -> VLMResponse:
        self._stats["logical_calls"] += 1
        request_kwargs = {"system": system, "image_paths": list(image_paths), "max_tokens": max_tokens}
        first, first_network_retries = self._request_with_retry(prompt=prompt, **request_kwargs)
        finish_reason = str(first.get("finish_reason") or "stop")
        text = str(first.get("text") or "")
        try:
            if finish_reason == "length":
                raise TruncatedResponseError("response reached token limit")
            payload = parse_strict_json(text, required_keys=required_keys)
            return VLMResponse(text, payload, finish_reason, diagnostics={"network_retry_count": first_network_retries})
        except JsonResponseError as first_error:
            if not repair_prompt:
                raise
            self._stats["compact_retries"] += 1
            repaired, repair_network_retries = self._request_with_retry(prompt=repair_prompt, **request_kwargs)
            repaired_text = str(repaired.get("text") or "")
            repaired_finish = str(repaired.get("finish_reason") or "stop")
            if repaired_finish == "length":
                raise TruncatedResponseError("compact retry reached token limit")
            payload = parse_strict_json(repaired_text, required_keys=required_keys)
            return VLMResponse(
                repaired_text,
                payload,
                repaired_finish,
                True,
                {
                    "first_error": str(first_error),
                    "network_retry_count": first_network_retries + repair_network_retries,
                },
            )


class OpenRouterVLM:
    def __init__(self, *, model: str, image_root: Path, timeout: int = 120):
        self.model = model
        self.image_root = image_root
        self.timeout = timeout
        self.api_base = (os.environ.get("OPENROUTER_BASE_URL") or os.environ.get("PCB_CAPTIONER_API_BASE") or "https://openrouter.ai/api/v1").rstrip("/")
        self.api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("PCB_CAPTIONER_API_KEY")
        if not self.api_key:
            raise RuntimeError("OpenRouter API key is not configured")
        self.structured = StructuredVLMClient(self._request)

    def _image_url(self, value: str) -> str:
        path = Path(value)
        if not path.is_absolute():
            path = self.image_root / path
        if not path.exists():
            raise FileNotFoundError(path)
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"

    def _request(self, *, prompt: str, system: str, image_paths: Iterable[str], max_tokens: int) -> Dict[str, Any]:
        try:
            import requests
        except ModuleNotFoundError as exc:
            raise RuntimeError("OpenRouterVLM requires requests") from exc
        content = [{"type": "text", "text": f"SYSTEM:\n{system}\n\nUSER:\n{prompt}"}]
        content.extend({"type": "image_url", "image_url": {"url": self._image_url(path)}} for path in image_paths if path)
        response = requests.post(
            f"{self.api_base}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={"model": self.model, "max_tokens": max_tokens, "temperature": 0.0, "messages": [{"role": "user", "content": content}]},
            timeout=self.timeout,
        )
        response.raise_for_status()
        response_payload = response.json()
        choice = response_payload["choices"][0]
        value = choice["message"]["content"]
        text = "\n".join(str(row.get("text", "")) for row in value) if isinstance(value, list) else str(value)
        return {
            "text": text,
            "finish_reason": choice.get("finish_reason") or "stop",
            "usage": response_payload.get("usage") or {},
        }

    def json(self, **kwargs: Any) -> VLMResponse:
        return self.structured.generate_json(**kwargs)

    def generate_json(self, **kwargs: Any) -> VLMResponse:
        return self.structured.generate_json(**kwargs)

    def call_stats(self) -> Dict[str, Any]:
        return self.structured.call_stats()
