#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

from methods import ADAPTERS
from sweep_common import append_jsonl, latest_by_sample, read_jsonl
from usage_client import UsageAwareOpenRouterClient, stats_delta


def load_model_info(path: Path, model: str) -> Dict[str, Any]:
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    records = {row["id"]: row for row in snapshot["models"]}
    if model not in records or records[model]["status"] != "available" or not records[model]["supports_image"]:
        raise ValueError(f"model is not currently available with image input: {model}")
    return records[model]


def write_report(output: Path, method: str, model: str, expected: int) -> Dict[str, Any]:
    latest = latest_by_sample(read_jsonl(output / "trace.jsonl"))
    completed = [row for row in latest.values() if row.get("status") == "ok"]
    correct = sum(bool(row.get("correct")) for row in completed)
    calls = read_jsonl(output / "calls.jsonl")
    totals = {
        "logical_calls": len(calls),
        "http_attempts": sum(float(row.get("http_attempts", 0)) for row in calls),
        **{key: sum(float(row.get(key, 0)) for row in calls) for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cost_usd")},
    }
    report = {
        "method": method, "model": model, "expected": expected, "unique": len(latest),
        "completed": len(completed), "failures": expected - len(completed), "correct": correct,
        "strict_accuracy": correct / expected if expected else 0.0,
        "completed_accuracy": correct / len(completed) if completed else 0.0,
        "failure_rate": (expected - len(completed)) / expected if expected else 0.0,
        "logical_calls_per_question": totals["logical_calls"] / len(latest) if latest else 0.0,
        "http_attempts_per_question": totals["http_attempts"] / len(latest) if latest else 0.0,
        "mean_latency_s": sum(float(row.get("latency_s", 0)) for row in latest.values()) / len(latest) if latest else 0.0,
        **{key: totals[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cost_usd")},
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=sorted(ADAPTERS), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--model-snapshot", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--sample-ids", type=Path)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--budget-path", type=Path)
    ap.add_argument("--budget-usd", type=float, default=0.0)
    args = ap.parse_args()

    rows = read_jsonl(args.input)
    selected: Optional[set] = None
    if args.sample_ids:
        selected = {line.strip() for line in args.sample_ids.read_text(encoding="utf-8").splitlines() if line.strip()}
        rows = [row for row in rows if row["sample_id"] in selected]
        if len(rows) != len(selected):
            raise ValueError("sample selection does not match frozen input")
    if len(rows) != len({row["sample_id"] for row in rows}):
        raise ValueError("duplicate sample IDs in input")
    gold = {row["sample_id"]: row["gold_answer"] for row in read_jsonl(args.gold)}
    args.output.mkdir(parents=True, exist_ok=True)
    trace_path, calls_path = args.output / "trace.jsonl", args.output / "calls.jsonl"
    if not args.resume:
        trace_path.write_text("", encoding="utf-8")
        calls_path.write_text("", encoding="utf-8")
    done = latest_by_sample(read_jsonl(trace_path)) if args.resume else {}
    info = load_model_info(args.model_snapshot, args.model)
    client = UsageAwareOpenRouterClient(args.model, info, calls_path, budget_path=args.budget_path, budget_usd=args.budget_usd)
    adapter = ADAPTERS[args.method](client)

    for index, row in enumerate(rows, 1):
        if done.get(row["sample_id"], {}).get("status") == "ok":
            continue
        before, started = client.snapshot(), time.monotonic()
        item: Dict[str, Any] = {"sample_id": row["sample_id"], "method": args.method, "model": args.model, "index": index}
        try:
            if not Path(row["image_path"]).exists():
                raise FileNotFoundError(row["image_path"])
            prediction, raw = adapter.run(row)
            status = "ok" if prediction else "parse_error"
            item.update({"prediction": prediction, "raw": raw, "status": status})
        except Exception as exc:
            item.update({"prediction": None, "status": "error", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        item["usage"] = stats_delta(client.snapshot(), before)
        item["latency_s"] = time.monotonic() - started
        item["gold"] = gold[row["sample_id"]]
        item["correct"] = item.get("prediction") == item["gold"]
        append_jsonl(trace_path, item)
        print(json.dumps({key: item.get(key) for key in ("sample_id", "status", "prediction", "correct", "usage", "latency_s")}), flush=True)

    report = write_report(args.output, args.method, args.model, len(rows))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["completed"] == len(rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
