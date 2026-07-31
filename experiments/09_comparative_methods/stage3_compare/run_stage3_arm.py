#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import dataclasses
import json
import mimetypes
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from stage3_agents import run_chateval, run_reconcile
from stage3_common import append_jsonl, candidate_digest, latest_by_sample, read_jsonl, validate_prediction, write_jsonl


def image_content(path: str) -> Dict[str, Any]:
    image = Path(path)
    if not image.exists():
        raise FileNotFoundError(image)
    mime = mimetypes.guess_type(image.name)[0] or "image/png"
    data = base64.b64encode(image.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "value"):
        return _jsonable(value.value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _delta(after: Dict[str, Any], before: Dict[str, Any], key: str) -> int:
    return int(after.get(key, 0)) - int(before.get(key, 0))


def _client_stats(client: Any) -> Dict[str, Any]:
    if hasattr(client, "stats"):
        return dict(client.stats())
    return {"calls": int(getattr(client, "calls", 0)), "http_attempts": int(getattr(client, "calls", 0))}


class CCEARunner:
    def __init__(self, model: str, manifest: Path, image_root: Path, aha_root: Path):
        sys.path.insert(0, str(aha_root))
        from eviscale.adapters.task2 import load_manifest
        from eviscale.config import AHAConfig
        from eviscale.vlm_client import OpenRouterVLM
        self._SourceHypothesis = __import__("eviscale.contracts", fromlist=["SourceHypothesis"]).SourceHypothesis
        self._run = __import__("eviscale.pipeline", fromlist=["_run_adjudication"])._run_adjudication
        self.samples = {s.sample_id: s for s in load_manifest(manifest)}
        self.client = OpenRouterVLM(model=model, image_root=image_root)
        self.config = AHAConfig(model=model)

    def run(self, record: Dict[str, Any]) -> Dict[str, Any]:
        sample = self.samples[record["sample_id"]]
        # Gold is deliberately removed even from the in-memory object passed to CCEA.
        sample = dataclasses.replace(sample, answer=None)
        cards = {source: self._SourceHypothesis.from_payload(source, payload) for source, payload in record["candidate_cards"].items()}
        before = self.client.call_stats()
        decision, adjudication = self._run(self.client, sample, cards, self.config)
        after = self.client.call_stats()
        decision_json = _jsonable(decision)
        prediction = validate_prediction(decision_json.get("final_answer"), record["allowed_answers"])
        unresolved = decision_json.get("evidence_status") == "UNRESOLVED" or decision_json.get("status") == "UNRESOLVED"
        return {
            "prediction": prediction,
            "formal_prediction": None if unresolved else prediction,
            "forced_choice": bool(decision_json.get("forced_choice_used")),
            "logical_calls": _delta(after, before, "logical_calls"),
            "api_attempts": _delta(after, before, "http_attempts"),
            "api_stats": {k: int(after.get(k, 0)) - int(before.get(k, 0)) for k in ("http_successes", "http_failures", "network_retries", "compact_retries")},
            "ccea_replay": {"decision": decision_json, "adjudication": _jsonable(adjudication)},
        }


def _load_chat_client(model: str, parent: Path):
    sys.path.insert(0, str(parent))
    from jinbin_common_client import OpenRouterClient
    return OpenRouterClient(model=model)


def _selected_ids(path: Optional[Path]) -> Optional[set[str]]:
    if path is None:
        return None
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _seed(trace: Path, seed_trace: Optional[Path], records: Dict[str, Dict[str, Any]]) -> None:
    if trace.exists() or seed_trace is None or not seed_trace.exists():
        return
    accepted = []
    for row in latest_by_sample(read_jsonl(seed_trace)).values():
        sid = str(row.get("sample_id"))
        if sid in records and row.get("status") == "ok" and row.get("candidate_digest") == records[sid]["candidate_digest"]:
            accepted.append(row)
    write_jsonl(trace, accepted)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("ccea", "chateval", "reconcile"))
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", default="qwen/qwen3-vl-30b-a3b-instruct")
    ap.add_argument("--manifest", type=Path, default=Path("/work/home/pcbcite_0601/runs/task2_choice_full_splits_170_50_50_20260705/grouped_seed13_170_50_50.jsonl"))
    ap.add_argument("--image-root", type=Path, default=Path("/work/home/pcbcite_vlm/Task2-Image-Text-QA_and_CQ_evaluation"))
    ap.add_argument("--aha-root", type=Path, default=Path("/work/home/PCB_AHA/AHA_core_method"))
    ap.add_argument(
        "--jinbin-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "common",
    )
    ap.add_argument("--sample-ids", type=Path)
    ap.add_argument("--seed-trace", type=Path)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    source = read_jsonl(args.input)
    ids = _selected_ids(args.sample_ids)
    if ids is not None:
        source = [r for r in source if str(r["sample_id"]) in ids]
        if len(source) != len(ids):
            raise ValueError("sample ID selection contains IDs absent from frozen input")
    records = {str(r["sample_id"]): r for r in source}
    if len(records) != len(source):
        raise ValueError("input has duplicate sample IDs")
    for row in source:
        if row.get("candidate_digest") != candidate_digest(row["candidate_cards"]):
            raise ValueError(f"candidate hash mismatch: {row['sample_id']}")
    gold = {str(r["sample_id"]): str(r["gold_answer"]) for r in read_jsonl(args.gold)}
    if any(sid not in gold for sid in records):
        raise ValueError("gold file does not cover every selected sample")
    original_path = args.input.parent / "ccea_original" / args.input.name
    ccea_original = latest_by_sample(read_jsonl(original_path)) if args.arm == "ccea" and original_path.exists() else {}

    args.output.mkdir(parents=True, exist_ok=True)
    trace = args.output / "trace.jsonl"
    _seed(trace, args.seed_trace, records)
    existing = latest_by_sample(read_jsonl(trace)) if args.resume and trace.exists() else {}
    if not args.resume:
        write_jsonl(trace, [])
        existing = {}
    if args.arm == "ccea":
        runner: Any = CCEARunner(args.model, args.manifest, args.image_root, args.aha_root)
    else:
        runner = _load_chat_client(args.model, args.jinbin_root)

    def attempt(record: Dict[str, Any], deferred_round: int) -> Dict[str, Any]:
        start = time.monotonic()
        before_stats = _client_stats(runner) if args.arm != "ccea" else {}
        base = {"sample_id": record["sample_id"], "candidate_digest": record["candidate_digest"], "arm": args.arm, "model": args.model, "deferred_round": deferred_round}
        try:
            if args.arm == "ccea":
                result = runner.run(record)
            elif args.arm == "chateval":
                result = run_chateval(runner, record, image_loader=image_content)
            else:
                result = run_reconcile(runner, record, image_loader=image_content)
            if args.arm != "ccea":
                after_stats = _client_stats(runner)
                result["api_attempts"] = _delta(after_stats, before_stats, "http_attempts")
                result["usage"] = {
                    key: float(after_stats.get(key, 0)) - float(before_stats.get(key, 0))
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cost_usd")
                }
            prediction = validate_prediction(result["prediction"], record["allowed_answers"])
            base.update(result)
            base.update({"prediction": prediction, "status": "ok", "gold": gold[record["sample_id"]], "correct": prediction == gold[record["sample_id"]]})
            if args.arm == "ccea" and record["sample_id"] in ccea_original:
                base["ccea_original"] = ccea_original[record["sample_id"]]
        except Exception as exc:
            after_stats = _client_stats(runner) if args.arm != "ccea" else {}
            base.update({"prediction": None, "status": "deferred_failure", "gold": gold[record["sample_id"]], "correct": False, "logical_calls": 0, "api_attempts": _delta(after_stats, before_stats, "http_attempts") if args.arm != "ccea" else 0, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        base["latency_s"] = time.monotonic() - start
        return base

    pending = [r for r in source if existing.get(r["sample_id"], {}).get("status") != "ok"]
    failed = []
    for record in pending:
        row = attempt(record, 0); append_jsonl(trace, row)
        if row["status"] != "ok": failed.append(record)
        print(json.dumps({k: row.get(k) for k in ("sample_id", "status", "prediction", "correct", "logical_calls", "api_attempts", "latency_s")}), flush=True)
    for record in failed:
        row = attempt(record, 1); append_jsonl(trace, row)
        print(json.dumps({k: row.get(k) for k in ("sample_id", "status", "prediction", "correct", "logical_calls", "api_attempts", "latency_s")}), flush=True)

    final = latest_by_sample(read_jsonl(trace))
    final = {sid: row for sid, row in final.items() if sid in records}
    ok = [r for r in final.values() if r.get("status") == "ok"]
    violations = sum(r.get("prediction") not in records[sid]["allowed_answers"] for sid, r in final.items() if r.get("prediction"))
    report = {
        "arm": args.arm, "model": args.model, "expected": len(records), "unique": len(final), "completed": len(ok),
        "failures": len(records) - len(ok), "candidate_lock_violations": violations,
        "accuracy": sum(bool(r.get("correct")) for r in ok) / len(ok) if ok else None,
        "mean_logical_calls": sum(float(r.get("logical_calls", 0)) for r in ok) / len(ok) if ok else None,
        "mean_api_attempts": sum(float(r.get("api_attempts", 0)) for r in ok) / len(ok) if ok else None,
        "mean_latency_s": sum(float(r.get("latency_s", 0)) for r in ok) / len(ok) if ok else None,
    }
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if len(final) == len(records) and len(ok) == len(records) and violations == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
