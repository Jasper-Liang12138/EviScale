#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from stage3_common import allowed_answers, candidate_digest, canonical_json, file_sha256, read_jsonl, write_jsonl


RUN_DIRS = {
    "run1": "task2_simple_kimi_v1_eval100_run1_retry",
    "run2": "task2_simple_kimi_v1_eval100_run2_retry",
    "run3": "task2_simple_kimi_v1_eval100_run3_retry",
}
EXPECTED_ORACLE = {"run1": 0.79, "run2": 0.79, "run3": 0.77}
EXPECTED_GAPS = {"run1": 8, "run2": 10, "run3": 8}
FORBIDDEN_KEYS = {"gold", "gold_answer", "gold_option_text", "decision", "admission", "source_reliability", "historical_accuracy"}


def _contains_forbidden(value: Any) -> List[str]:
    found: List[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).lower() in FORBIDDEN_KEYS:
                found.append(str(key))
            found.extend(_contains_forbidden(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(_contains_forbidden(child))
    return found


def prepare(manifest_path: Path, image_root: Path, artifacts_root: Path, output: Path) -> Dict[str, Any]:
    manifest_rows = read_jsonl(manifest_path)
    manifest = {str(r["sample_id"]): r for r in manifest_rows}
    if len(manifest) != len(manifest_rows):
        raise ValueError("manifest has duplicate sample IDs")
    output.mkdir(parents=True, exist_ok=True)
    (output / "ccea_original").mkdir(exist_ok=True)
    locks: Dict[str, Any] = {"schema_version": 1, "runs": {}}
    common_gold: Dict[str, str] = {}

    for run, dirname in RUN_DIRS.items():
        trace_path = artifacts_root / dirname / "trace.jsonl"
        report_path = artifacts_root / dirname / "report.json"
        source = read_jsonl(trace_path)
        if len(source) != 100 or len({r["sample_id"] for r in source}) != 100:
            raise ValueError(f"{run}: expected exactly 100 unique source records")
        public, originals = [], []
        for trace in source:
            sid = str(trace["sample_id"])
            if sid not in manifest:
                raise ValueError(f"{run}: missing manifest row {sid}")
            meta = manifest[sid]
            gold = str(trace.get("gold_answer") or meta["answer"]).upper()
            if str(meta["answer"]).upper() != gold:
                raise ValueError(f"{run}:{sid}: manifest/trace gold mismatch")
            if sid in common_gold and common_gold[sid] != gold:
                raise ValueError(f"{sid}: gold differs across runs")
            common_gold[sid] = gold
            cards = trace.get("hypotheses")
            if not isinstance(cards, dict) or list(cards) != ["baseline", "raw", "skill"]:
                raise ValueError(f"{run}:{sid}: candidate card order/payload is invalid")
            allowed = allowed_answers(cards)
            if not allowed:
                raise ValueError(f"{run}:{sid}: no non-empty locked answer")
            image_path = Path(str(meta["image_path"]))
            if not image_path.is_absolute():
                image_path = image_root / image_path
            record = {
                "sample_id": sid,
                "image_path": str(image_path),
                "question": meta["question"],
                "options": meta["options"],
                "candidate_cards": cards,
                "allowed_answers": allowed,
                "candidate_digest": candidate_digest(cards),
            }
            leaks = _contains_forbidden(record)
            if leaks:
                raise ValueError(f"{run}:{sid}: forbidden inference fields: {sorted(set(leaks))}")
            public.append(record)
            decision = trace.get("decision") or {}
            formal = None if decision.get("evidence_status") == "UNRESOLVED" or decision.get("status") == "UNRESOLVED" else decision.get("final_answer")
            originals.append({
                "sample_id": sid, "candidate_digest": record["candidate_digest"],
                "strict_answer": decision.get("final_answer"), "formal_answer": formal,
                "evidence_status": decision.get("evidence_status"),
                "forced_choice_used": bool(decision.get("forced_choice_used")),
            })
        oracle = sum(common_gold[r["sample_id"]] in r["allowed_answers"] for r in public) / 100
        if abs(oracle - EXPECTED_ORACLE[run]) > 1e-12:
            raise ValueError(f"{run}: Candidate Oracle {oracle:.2%} != expected {EXPECTED_ORACLE[run]:.2%}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if abs(float(report["candidate_oracle_accuracy"]) - oracle) > 1e-12:
            raise ValueError(f"{run}: recomputed oracle differs from report")
        gaps = [str(x["sample_id"]) for x in report["ccea_oracle_gap_cases"]]
        if len(gaps) != EXPECTED_GAPS[run]:
            raise ValueError(f"{run}: expected {EXPECTED_GAPS[run]} oracle-gap cases, got {len(gaps)}")
        original_by_id = {r["sample_id"]: r for r in originals}
        controls = [
            r["sample_id"] for r in public
            if r["sample_id"] not in set(gaps)
            and common_gold[r["sample_id"]] in r["allowed_answers"]
            and original_by_id[r["sample_id"]]["strict_answer"] == common_gold[r["sample_id"]]
        ]
        controls.sort(key=lambda sid: hashlib.sha256(f"{run}:{sid}".encode()).hexdigest())
        pilot = gaps + controls[:20]
        if len(pilot) != len(gaps) + 20 or len(set(pilot)) != len(pilot):
            raise ValueError(f"{run}: pilot selection is incomplete or overlapping")
        write_jsonl(output / f"{run}.jsonl", public)
        write_jsonl(output / "ccea_original" / f"{run}.jsonl", originals)
        (output / f"pilot_{run}.txt").write_text("\n".join(pilot) + "\n", encoding="utf-8")
        aggregate = hashlib.sha256("\n".join(canonical_json(r) for r in public).encode()).hexdigest()
        locks["runs"][run] = {
            "source_trace": str(trace_path), "source_trace_sha256": file_sha256(trace_path),
            "source_report_sha256": file_sha256(report_path), "record_count": 100,
            "candidate_oracle": oracle, "candidate_oracle_correct": int(oracle * 100),
            "oracle_gap_count": len(gaps), "pilot_count": len(pilot),
            "public_input_sha256": file_sha256(output / f"{run}.jsonl"),
            "canonical_records_sha256": "sha256:" + aggregate,
        }

    write_jsonl(output / "gold.jsonl", [{"sample_id": sid, "gold_answer": gold} for sid, gold in sorted(common_gold.items())])
    (output / "smoke.txt").write_text(sorted(common_gold)[0] + "\n", encoding="utf-8")
    locks["gold_sha256"] = file_sha256(output / "gold.jsonl")
    (output / "input_lock.json").write_text(json.dumps(locks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return locks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("/work/home/pcbcite_0601/runs/task2_choice_full_splits_170_50_50_20260705/grouped_seed13_170_50_50.jsonl"))
    ap.add_argument("--image-root", type=Path, default=Path("/work/home/pcbcite_vlm/Task2-Image-Text-QA_and_CQ_evaluation"))
    ap.add_argument("--artifacts-root", type=Path, default=Path("/work/home/PCB_AHA/artifacts/development"))
    ap.add_argument("--output", type=Path, default=Path("stage3_inputs"))
    args = ap.parse_args()
    locks = prepare(args.manifest, args.image_root, args.artifacts_root, args.output)
    print(json.dumps(locks, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
