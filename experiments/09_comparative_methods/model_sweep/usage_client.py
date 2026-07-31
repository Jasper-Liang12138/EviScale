from __future__ import annotations

import json
import os
import fcntl
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from sweep_common import append_jsonl


class UsageAwareOpenRouterClient:
    def __init__(
        self,
        model: str,
        model_info: Dict[str, Any],
        calls_path: Path,
        transport: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        budget_path: Optional[Path] = None,
        budget_usd: float = 0.0,
    ):
        self.model = model
        self.info = model_info
        self.calls_path = calls_path
        self.base = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
        self.key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENROUTER_KEY")
        self.transport = transport or self._request
        self.budget_path = budget_path
        self.budget_usd = budget_usd
        self.supported = set(model_info.get("supported_parameters") or [])
        self._lock = threading.Lock()
        self._stats = {"logical_calls": 0, "http_attempts": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost_usd": 0.0}

    def _budget(self, add: float = 0.0) -> float:
        if not self.budget_path or self.budget_usd <= 0:
            return 0.0
        self.budget_path.parent.mkdir(parents=True, exist_ok=True)
        with self.budget_path.open("a+", encoding="utf-8") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            stream.seek(0)
            try:
                data = json.load(stream)
            except (json.JSONDecodeError, ValueError):
                data = {"spent_usd": 0.0}
            spent = float(data.get("spent_usd") or 0.0)
            if add:
                spent += add
                stream.seek(0); stream.truncate(); json.dump({"spent_usd": spent}, stream); stream.flush()
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            return spent

    def _request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(payload).encode(), method="POST")
        req.add_header("Authorization", "Bearer " + (self.key or ""))
        req.add_header("Content-Type", "application/json")
        req.add_header("HTTP-Referer", "https://github.com/PCB-AHA")
        with urllib.request.urlopen(req, timeout=180) as response:
            return json.loads(response.read().decode())

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._stats)

    def _estimate_cost(self, usage: Dict[str, Any]) -> float:
        pricing = self.info.get("pricing") or {}
        return (
            int(usage.get("prompt_tokens") or 0) * float(pricing.get("prompt") or 0)
            + int(usage.get("completion_tokens") or 0) * float(pricing.get("completion") or 0)
        )

    @staticmethod
    def _content(data: Dict[str, Any]) -> str:
        message = data["choices"][0]["message"]
        value = message.get("content")
        if value is None or value == "":
            value = message.get("reasoning") or message.get("reasoning_content") or ""
        if isinstance(value, list):
            return "\n".join(str(x.get("text", "")) for x in value if isinstance(x, dict))
        return str(value)

    def chat(self, messages: list, temperature: float, max_tokens: int, *, sample_id: str, stage: str) -> str:
        if self.budget_usd > 0 and self._budget() >= self.budget_usd:
            raise RuntimeError(f"shared experiment budget reached: ${self.budget_usd:.2f}")
        payload: Dict[str, Any] = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "usage": {"include": True}}
        provider_order = [item.strip() for item in os.environ.get("OPENROUTER_PROVIDER_ORDER", "").split(",") if item.strip()]
        if provider_order:
            payload["provider"] = {"order": provider_order, "allow_fallbacks": False}
        if "temperature" in self.supported:
            payload["temperature"] = temperature
        if self.model == "openai/gpt-5-nano" and "reasoning" in self.supported:
            payload["reasoning"] = {"effort": "low"}
        call_id = str(uuid.uuid4())
        started = time.monotonic()
        attempts, last = 0, None
        with self._lock:
            self._stats["logical_calls"] += 1
        for attempt in range(3):
            attempts += 1
            with self._lock:
                self._stats["http_attempts"] += 1
            try:
                data = self.transport(payload)
                text = self._content(data)
                usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                reported = usage.get("cost")
                cost = float(reported) if reported is not None else self._estimate_cost(usage)
                source = "reported" if reported is not None else "estimated"
                record = {
                    "call_id": call_id, "sample_id": sample_id, "stage": stage, "model": self.model,
                    "provider": data.get("provider"), "response_model": data.get("model"),
                    "http_attempts": attempts, "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                    "total_tokens": int(usage.get("total_tokens") or 0), "cost_usd": cost,
                    "cost_source": source, "latency_s": time.monotonic() - started, "status": "ok",
                }
                with self._lock:
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        self._stats[key] += record[key]
                    self._stats["cost_usd"] += cost
                    append_jsonl(self.calls_path, record)
                self._budget(cost)
                return text
            except urllib.error.HTTPError as exc:
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:2000]
                except Exception:
                    detail = ""
                last = RuntimeError(f"HTTP {exc.code}: {detail or exc.reason}")
                if 400 <= exc.code < 500 and exc.code not in {408, 429}:
                    break
                if attempt < 2:
                    time.sleep(2 ** attempt)
            except (urllib.error.URLError, KeyError, IndexError, TimeoutError, ValueError) as exc:
                last = exc
                if attempt < 2:
                    time.sleep(2 ** attempt)
        record = {
            "call_id": call_id, "sample_id": sample_id, "stage": stage, "model": self.model,
            "http_attempts": attempts, "cost_usd": 0.0, "latency_s": time.monotonic() - started,
            "status": "error", "error": f"{type(last).__name__}: {last}",
        }
        with self._lock:
            append_jsonl(self.calls_path, record)
        raise RuntimeError(f"OpenRouter call failed: {last}")


def stats_delta(after: Dict[str, Any], before: Dict[str, Any]) -> Dict[str, Any]:
    return {key: after.get(key, 0) - before.get(key, 0) for key in after}
