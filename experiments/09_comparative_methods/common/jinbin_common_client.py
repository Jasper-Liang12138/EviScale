import json
import os
import threading
import time
import urllib.error
import urllib.request


class OpenRouterClient:
    def __init__(self, model=None, transport=None):
        self.model = model or os.environ.get("MODEL", "qwen/qwen3-vl-30b-a3b-instruct")
        self.base = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
        self.key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENROUTER_KEY")
        self.transport = transport or self._request
        self.calls = 0
        self._lock = threading.Lock()
        self._stats = {"http_attempts": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost_usd": 0.0}

    def _request(self, payload):
        body = json.dumps(payload).encode()
        req = urllib.request.Request(self.base + "/chat/completions", data=body, method="POST")
        req.add_header("Authorization", "Bearer " + (self.key or ""))
        req.add_header("Content-Type", "application/json")
        req.add_header("HTTP-Referer", "https://github.com/PCB-AHA")
        with urllib.request.urlopen(req, timeout=120) as response:
            return json.loads(response.read().decode())

    def chat(self, messages, temperature=0.2, max_tokens=600):
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "usage": {"include": True}}
        if self.model == "openai/gpt-5-nano":
            payload["reasoning"] = {"effort": "low"}
        else:
            payload["temperature"] = temperature
        provider_order = [value.strip() for value in os.environ.get("OPENROUTER_PROVIDER_ORDER", "").split(",") if value.strip()]
        if provider_order:
            payload["provider"] = {"order": provider_order, "allow_fallbacks": False}
        last = None
        for attempt in range(3):
            try:
                with self._lock:
                    self.calls += 1
                    self._stats["http_attempts"] += 1
                data = self.transport(payload)
                message = data["choices"][0]["message"]
                content = message.get("content") or message.get("reasoning") or message.get("reasoning_content") or ""
                usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                with self._lock:
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        self._stats[key] += int(usage.get(key) or 0)
                    self._stats["cost_usd"] += float(usage.get("cost") or 0.0)
                return content
            except (urllib.error.HTTPError, urllib.error.URLError, KeyError, IndexError, TimeoutError) as exc:
                last = exc
                if attempt < 2:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"OpenRouter call failed: {last}")

    def stats(self):
        with self._lock:
            return {"calls": self.calls, **self._stats}
