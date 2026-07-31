from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from sweep_common import sha256_value


REQUESTED_MODELS = [
    "qwen/qwen3-vl-8b-instruct",
    "qwen/qwen3-vl-235b-a22b-instruct",
    "openai/gpt-5-nano",
    "google/gemini-2.5-flash-lite",
    "meta-llama/llama-4-maverick",
]
PENDING_MODELS = ["opengvlab/internvl3-78b"]


def fetch_catalog(url: str = "https://openrouter.ai/api/v1/models") -> List[Dict[str, Any]]:
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.load(response)["data"]


def build_snapshot(catalog: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_id = {str(item["id"]): item for item in catalog}
    records = []
    for model in REQUESTED_MODELS + PENDING_MODELS:
        item = by_id.get(model)
        image = bool(item and "image" in (item.get("architecture", {}).get("input_modalities") or []))
        records.append({
            "id": model,
            "status": "available" if item and image else ("unavailable" if model in REQUESTED_MODELS else "pending_unavailable"),
            "supports_image": image,
            "pricing": item.get("pricing", {}) if item else {},
            "context_length": item.get("context_length") if item else None,
            "supported_parameters": item.get("supported_parameters", []) if item else [],
            "architecture": item.get("architecture", {}) if item else {},
        })
    return {"schema_version": 1, "models": records, "catalog_digest": sha256_value(records)}


def save_snapshot(path: Path, snapshot: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
