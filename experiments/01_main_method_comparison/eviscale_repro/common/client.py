from __future__ import annotations

import base64
import mimetypes
import os
import re
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import requests

from .usage import Usage


DEFAULT_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class ModelClientError(RuntimeError):
    pass


@dataclass(frozen=True)
class Generation:
    text: str
    usage: dict[str, Any]
    provider: str
    model: str
    request_id: str
    finish_reason: str

    def trace(self, stage: str) -> dict[str, Any]:
        return {
            "stage": stage,
            "response": self.text,
            "usage": Usage.from_mapping(self.usage).to_dict(),
            "provider": self.provider,
            "model": self.model,
            "request_id": self.request_id,
            "finish_reason": self.finish_reason,
        }


def _redact(value: str, secret: str) -> str:
    result = str(value).replace(secret, "[REDACTED]") if secret else str(value)
    result = re.sub(r"Bearer\s+\S+", "Bearer [REDACTED]", result, flags=re.I)
    result = re.sub(r"sk-or-v1-[A-Za-z0-9_-]+", "[REDACTED]", result)
    return result[:1000]


class OpenRouterClient:
    def __init__(
        self,
        *,
        model: str,
        request_overrides: dict[str, Any] | None = None,
        endpoint: str = DEFAULT_ENDPOINT,
        timeout: float = 180.0,
        max_retries: int = 4,
        session: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.request_overrides = deepcopy(request_overrides or {})
        self.endpoint = endpoint
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.sleep = sleep

    @staticmethod
    def _image_part(path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise ModelClientError(f"image does not exist: {path.name}")
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{encoded}"},
        }

    @staticmethod
    def _with_image(
        messages: list[dict[str, Any]],
        image_path: Path,
    ) -> list[dict[str, Any]]:
        output = deepcopy(messages)
        user_indexes = [
            index for index, row in enumerate(output) if row.get("role") == "user"
        ]
        if not user_indexes:
            raise ModelClientError("at least one user message is required")
        index = user_indexes[-1]
        content = output[index].get("content", "")
        parts = (
            [{"type": "text", "text": content}]
            if isinstance(content, str)
            else list(content)
        )
        parts.append(OpenRouterClient._image_part(image_path))
        output[index]["content"] = parts
        return output

    def generate(
        self,
        *,
        messages: list[dict[str, Any]],
        image_path: Path,
        temperature: float | None,
        top_p: float | None,
        max_tokens: int | None,
        seed: int,
        stage: str,
        response_format: dict[str, Any] | None = None,
    ) -> Generation:
        del stage
        secret = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not secret:
            raise ModelClientError("OPENROUTER_API_KEY is not set")
        token_field = (
            "max_completion_tokens"
            if self.model.startswith(("openai/gpt-5", "google/"))
            else "max_tokens"
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._with_image(messages, image_path),
            "seed": int(seed),
        }
        if max_tokens is not None:
            payload[token_field] = int(max_tokens)
        if not self.model.startswith("openai/gpt-5"):
            if temperature is not None:
                payload["temperature"] = float(temperature)
            if top_p is not None:
                payload["top_p"] = float(top_p)
        if response_format is not None:
            payload["response_format"] = deepcopy(response_format)
        payload.update(deepcopy(self.request_overrides))
        headers = {
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
        }
        response = None
        for retry_index in range(self.max_retries + 1):
            try:
                response = self.session.post(
                    self.endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
            except requests.RequestException as error:
                if retry_index >= self.max_retries:
                    raise ModelClientError(
                        _redact(f"model request failed: {type(error).__name__}", secret)
                    ) from error
                self.sleep(min(float(2**retry_index), 30.0))
                continue
            if response.status_code < 400:
                break
            if (
                response.status_code not in RETRYABLE_STATUS
                or retry_index >= self.max_retries
            ):
                raise ModelClientError(f"model request returned HTTP {response.status_code}")
            retry_after = response.headers.get("Retry-After")
            try:
                delay = float(retry_after) if retry_after else float(2**retry_index)
            except ValueError:
                delay = float(2**retry_index)
            self.sleep(min(delay, 30.0))
        if response is None:
            raise ModelClientError("model request returned no response")
        try:
            body = response.json()
            choice = body["choices"][0]
            content = choice["message"]["content"]
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
            raise ModelClientError("invalid model response") from error
        text = (
            "\n".join(str(row.get("text", "")) for row in content)
            if isinstance(content, list)
            else str(content)
        )
        returned_model = str(body.get("model") or "")
        if returned_model and returned_model != self.model:
            raise ModelClientError(
                f"model drift: requested {self.model}, returned {returned_model}"
            )
        return Generation(
            text=text,
            usage=dict(body.get("usage") or {}),
            provider=str(body.get("provider") or ""),
            model=returned_model or self.model,
            request_id=str(body.get("id") or ""),
            finish_reason=str(choice.get("finish_reason") or "stop"),
        )
