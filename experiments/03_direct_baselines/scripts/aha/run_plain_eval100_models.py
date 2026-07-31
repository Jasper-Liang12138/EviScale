#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import requests


DEFAULT_MODELS = {
    "qwen3_vl_30b": "qwen/qwen3-vl-30b-a3b-instruct",
    "qwen3_vl_8b": "qwen/qwen3-vl-8b-instruct",
    "qwen3_vl_235b": "qwen/qwen3-vl-235b-a22b-instruct",
    "gpt5_nano": "openai/gpt-5-nano",
    "gemini_25_flash_lite": "google/gemini-2.5-flash-lite",
    "llama4_maverick": "meta-llama/llama-4-maverick",
}

SYSTEM_PROMPT = (
    "You answer multiple-choice visual questions. "
    "Use the image and the question/options. "
    "Your first visible character must be exactly one answer letter: A, B, C, D, or E. "
    "Output that single letter only. No explanation."
)

ANSWER_RE = re.compile(r"\b([ABCDE])\b", re.IGNORECASE)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def selected_eval_rows(path: Path, splits: set[str], limit: int) -> List[Dict[str, Any]]:
    rows = [row for row in read_jsonl(path) if str(row.get("split") or "") in splits]
    return rows[:limit]


def image_url(image_root: Path, value: str) -> str:
    path = Path(value)
    if not path.is_absolute():
        path = image_root / path
    if not path.exists():
        raise FileNotFoundError(path)
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def sample_prompt(sample: Dict[str, Any]) -> str:
    options = "\n".join(f"{letter}. {text}" for letter, text in sample["options"])
    return (
        f"Question:\n{sample['question']}\n\n"
        f"Options:\n{options}\n\n"
        "Return only the best answer letter."
    )


def parse_answer(text: str) -> Optional[str]:
    cleaned = str(text or "").strip().upper()
    if cleaned in {"A", "B", "C", "D", "E"}:
        return cleaned
    match = ANSWER_RE.search(cleaned)
    return match.group(1).upper() if match else None


def load_completed(trace_path: Path) -> Dict[str, Dict[str, Any]]:
    if not trace_path.exists():
        return {}
    completed = {}
    with trace_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            completed[str(row["sample_id"])] = row
    return completed


def request_answer(
    *,
    api_base: str,
    api_key: str,
    model: str,
    image_root: Path,
    sample: Dict[str, Any],
    max_tokens: int,
    timeout: int,
) -> Dict[str, Any]:
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"SYSTEM:\n{SYSTEM_PROMPT}\n\nUSER:\n{sample_prompt(sample)}"},
                    {"type": "image_url", "image_url": {"url": image_url(image_root, sample["image_path"])}},
                ],
            }
        ],
    }
    reasoning_mode = "disabled"
    if "gpt-5" in model.lower():
        payload["reasoning"] = {"effort": "minimal"}
        reasoning_mode = "minimal_openrouter_required"
    else:
        payload["reasoning"] = {"enabled": False}
    response = requests.post(
        f"{api_base.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=timeout,
    )
    try:
        body = response.json()
    except ValueError:
        response.raise_for_status()
        raise RuntimeError(f"non-JSON response: {response.text[:300]}")
    if not response.ok or isinstance(body.get("error"), dict):
        error = body.get("error") if isinstance(body.get("error"), dict) else {"message": response.text[:300]}
        raise RuntimeError(f"OpenRouter error {response.status_code}: {error.get('message') or error}")
    choice = body["choices"][0]
    content = choice["message"].get("content", "")
    text = "\n".join(str(item.get("text", "")) for item in content) if isinstance(content, list) else str(content)
    prediction = parse_answer(text)
    return {
        "sample_id": sample["sample_id"],
        "gold": str(sample["answer"]).upper(),
        "prediction": prediction,
        "correct": prediction == str(sample["answer"]).upper(),
        "raw_text": text,
        "finish_reason": choice.get("finish_reason") or "",
        "provider": body.get("provider") or "",
        "response_id": body.get("id") or "",
        "usage": body.get("usage") or {},
        "reasoning_mode": reasoning_mode,
    }


def request_with_retries(**kwargs: Any) -> Dict[str, Any]:
    last_error: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            row = request_answer(**kwargs)
            row["attempt"] = attempt
            return row
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt == 3:
                break
            time.sleep(2 ** (attempt - 1))
    raise RuntimeError(str(last_error))


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_model(
    *,
    alias: str,
    model: str,
    samples: List[Dict[str, Any]],
    image_root: Path,
    out_root: Path,
    api_base: str,
    api_key: str,
    max_tokens: int,
    timeout: int,
    print_lock: threading.Lock,
) -> Dict[str, Any]:
    model_dir = out_root / alias
    model_dir.mkdir(parents=True, exist_ok=True)
    trace_path = model_dir / "trace.jsonl"
    report_path = model_dir / "report.json"
    completed = load_completed(trace_path)
    correct = sum(1 for row in completed.values() if row.get("correct") is True)
    processed = len(completed)
    with trace_path.open("a", encoding="utf-8") as trace:
        for sample in samples:
            sample_id = str(sample["sample_id"])
            if sample_id in completed:
                continue
            try:
                row = request_with_retries(
                    api_base=api_base,
                    api_key=api_key,
                    model=model,
                    image_root=image_root,
                    sample=sample,
                    max_tokens=max_tokens,
                    timeout=timeout,
                )
            except Exception as exc:  # noqa: BLE001
                row = {
                    "sample_id": sample_id,
                    "gold": str(sample["answer"]).upper(),
                    "prediction": None,
                    "correct": False,
                    "error": str(exc),
                }
            trace.write(json.dumps(row, ensure_ascii=False) + "\n")
            trace.flush()
            completed[sample_id] = row
            processed += 1
            if row.get("correct") is True:
                correct += 1
            report = summarize(alias, model, completed.values(), len(samples), max_tokens)
            write_json(report_path, report)
            with print_lock:
                print(
                    f"[{alias}] {processed}/{len(samples)} "
                    f"acc={report['accuracy']:.4f} correct={report['correct']} "
                    f"pred_empty={report['empty_predictions']} errors={report['errors']}",
                    flush=True,
                )
    report = summarize(alias, model, completed.values(), len(samples), max_tokens)
    write_json(report_path, report)
    return report


def summarize(
    alias: str, model: str, rows: Iterable[Dict[str, Any]], total: int, max_tokens: int,
) -> Dict[str, Any]:
    materialized = list(rows)
    correct = sum(1 for row in materialized if row.get("correct") is True)
    empty = sum(1 for row in materialized if not row.get("prediction"))
    errors = sum(1 for row in materialized if row.get("error"))
    return {
        "alias": alias,
        "model": model,
        "max_tokens": max_tokens,
        "prompt_policy": "first_visible_character_must_be_answer_letter",
        "total": total,
        "completed": len(materialized),
        "correct": correct,
        "accuracy": correct / len(materialized) if materialized else 0.0,
        "final_accuracy": correct / total if total else 0.0,
        "empty_predictions": empty,
        "errors": errors,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def parse_models(values: List[str]) -> Dict[str, str]:
    if not values:
        return dict(DEFAULT_MODELS)
    models = {}
    for value in values:
        if "=" in value:
            alias, model = value.split("=", 1)
        else:
            model = value
            alias = re.sub(r"[^a-zA-Z0-9]+", "_", model).strip("_").lower()
        models[alias] = model
    return models


def main() -> int:
    parser = argparse.ArgumentParser(description="Run plain short-answer MCQ eval100 for multiple VLMs.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--eval-splits", default="val,test")
    parser.add_argument("--eval-limit", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--model", action="append", default=[])
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("PCB_CAPTIONER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY or PCB_CAPTIONER_API_KEY is required")
    api_base = os.environ.get("OPENROUTER_BASE_URL") or os.environ.get("PCB_CAPTIONER_API_BASE") or "https://openrouter.ai/api/v1"
    splits = {item.strip() for item in args.eval_splits.split(",") if item.strip()}
    samples = selected_eval_rows(args.manifest, splits, args.eval_limit)
    if len(samples) != args.eval_limit:
        raise RuntimeError(f"expected {args.eval_limit} eval rows, got {len(samples)}")
    models = parse_models(args.model)
    args.out_root.mkdir(parents=True, exist_ok=True)
    write_json(args.out_root / "run_config.json", {
        "manifest": str(args.manifest),
        "image_root": str(args.image_root),
        "eval_splits": sorted(splits),
        "eval_limit": args.eval_limit,
        "max_tokens": args.max_tokens,
        "models": models,
    })

    print_lock = threading.Lock()
    reports = []
    with ThreadPoolExecutor(max_workers=len(models)) as executor:
        futures = [
            executor.submit(
                run_model,
                alias=alias,
                model=model,
                samples=samples,
                image_root=args.image_root,
                out_root=args.out_root,
                api_base=api_base,
                api_key=api_key,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                print_lock=print_lock,
            )
            for alias, model in models.items()
        ]
        for future in as_completed(futures):
            reports.append(future.result())
    reports.sort(key=lambda row: row["alias"])
    write_json(args.out_root / "summary.json", {"reports": reports})
    for report in reports:
        print(
            f"[done] {report['alias']} acc={report['accuracy']:.4f} "
            f"correct={report['correct']}/{report['completed']} errors={report['errors']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
