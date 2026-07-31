from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping


BASE_MODEL = "qwen/qwen3-vl-235b-a22b-thinking"
ROUTED_MODEL = f"{BASE_MODEL}:floor"
REASONING = {"max_tokens": 256, "exclude": True}
PROVIDER = {"only": ["novita"], "allow_fallbacks": False}
ALLOWED_MAX_TOKENS = {100, 300}


def shape_request(payload: Mapping[str, Any]) -> dict[str, Any]:
    try:
        max_tokens = int(payload["max_tokens"])
        temperature = float(payload.get("temperature", 0.0))
        top_p = float(payload.get("top_p", 1.0))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("invalid frozen transport request") from error
    if max_tokens not in ALLOWED_MAX_TOKENS:
        raise ValueError("unexpected output token limit")
    if payload.get("model") not in {BASE_MODEL, ROUTED_MODEL}:
        raise ValueError("unexpected model")
    if temperature != 0.0 or top_p != 1.0:
        raise ValueError("unexpected sampling parameters")

    outgoing = dict(payload)
    outgoing.update(
        {
            "model": ROUTED_MODEL,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": max_tokens,
            "reasoning": dict(REASONING),
            "provider": {"only": ["novita"], "allow_fallbacks": False},
        }
    )
    outgoing.pop("max_completion_tokens", None)
    return outgoing


class _TransportServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        *,
        api_key: str,
        upstream: str,
        audit_path: Path | None,
    ) -> None:
        super().__init__(address, _Handler)
        self.api_key = api_key
        self.upstream = upstream.rstrip("/")
        self.audit_path = audit_path
        self.audit_lock = threading.Lock()

    def audit(self, row: Mapping[str, Any]) -> None:
        if self.audit_path is None:
            return
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n"
        with self.audit_lock:
            with self.audit_path.open("a", encoding="utf-8") as stream:
                stream.write(line)


class _Handler(BaseHTTPRequestHandler):
    server: _TransportServer
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args: Any) -> None:
        return

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if not self.path.endswith("/chat/completions"):
            self._send(404, b'{"error":"not found"}', "application/json")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            incoming = json.loads(self.rfile.read(length))
            if not isinstance(incoming, Mapping):
                raise ValueError("request must be an object")
            outgoing = shape_request(incoming)
        except (TypeError, ValueError, json.JSONDecodeError):
            self._send(
                422,
                b'{"error":"request does not match the frozen protocol"}',
                "application/json",
            )
            return

        request = urllib.request.Request(
            f"{self.server.upstream}/chat/completions",
            data=json.dumps(outgoing, separators=(",", ":")).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.server.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=240) as response:
                status = int(response.status)
                body = response.read()
                content_type = response.headers.get("Content-Type", "application/json")
        except urllib.error.HTTPError as error:
            status = int(error.code)
            body = error.read()
            content_type = error.headers.get("Content-Type", "application/json")
        except Exception:
            status = 502
            body = b'{"error":{"message":"upstream transport failure"}}'
            content_type = "application/json"

        response_payload: Mapping[str, Any] = {}
        try:
            decoded = json.loads(body)
            if isinstance(decoded, Mapping):
                response_payload = decoded
        except (TypeError, ValueError, json.JSONDecodeError):
            pass
        usage = response_payload.get("usage")
        usage = usage if isinstance(usage, Mapping) else {}
        self.server.audit(
            {
                "at": datetime.now(timezone.utc).isoformat(),
                "status": status,
                "effective": {
                    "model": ROUTED_MODEL,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "max_tokens": outgoing["max_tokens"],
                    "reasoning": REASONING,
                    "provider": PROVIDER,
                },
                "actual_model": str(response_payload.get("model") or ""),
                "actual_provider": str(
                    response_payload.get("provider")
                    or response_payload.get("provider_name")
                    or ""
                ),
                "request_id": str(response_payload.get("id") or ""),
                "usage": {
                    key: usage[key]
                    for key in (
                        "prompt_tokens",
                        "completion_tokens",
                        "total_tokens",
                        "cost",
                    )
                    if key in usage
                },
            }
        )
        self._send(status, body, content_type)


class FrozenTransport:
    def __init__(
        self,
        *,
        api_key: str,
        upstream: str = "https://openrouter.ai/api/v1",
        audit_path: Path | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("OpenRouter API key is not configured")
        self.server = _TransportServer(
            ("localhost", 0),
            api_key=api_key,
            upstream=upstream,
            audit_path=audit_path,
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> "FrozenTransport":
        self.thread.start()
        return self

    def __exit__(self, *_args: Any) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
