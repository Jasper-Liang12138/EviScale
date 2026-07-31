#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sweep_common import sha256_value, write_jsonl


def prepare(manifest: Path, image_root: Path, output: Path, train_limit: int, eval_limit: int) -> dict:
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = rows[train_limit:train_limit + eval_limit]
    if len(selected) != eval_limit or len({r["sample_id"] for r in selected}) != eval_limit:
        raise ValueError(f"expected {eval_limit} unique eval records")
    public, gold = [], []
    for row in selected:
        image = Path(str(row["image_path"]))
        if not image.is_absolute():
            image = image_root / image
        public.append({
            "sample_id": row["sample_id"], "question": row["question"], "options": row["options"],
            "image_path": str(image),
        })
        gold.append({"sample_id": row["sample_id"], "gold_answer": str(row["answer"]).upper()})
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "eval100.jsonl", public)
    write_jsonl(output / "gold.jsonl", gold)
    (output / "smoke_ids.txt").write_text(str(public[0]["sample_id"]) + "\n", encoding="utf-8")
    lock = {
        "manifest": str(manifest), "train_limit": train_limit, "eval_limit": eval_limit,
        "public_digest": sha256_value(public), "gold_digest": sha256_value(gold),
        "sample_ids_digest": sha256_value([r["sample_id"] for r in public]),
    }
    (output / "eval100_lock.json").write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return lock


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("/work/home/pcbcite_0601/runs/task2_choice_full_splits_170_50_50_20260705/grouped_seed13_170_50_50.jsonl"))
    ap.add_argument("--image-root", type=Path, default=Path("/work/home/pcbcite_vlm/Task2-Image-Text-QA_and_CQ_evaluation"))
    ap.add_argument("--output", type=Path, default=Path("inputs"))
    ap.add_argument("--train-limit", type=int, default=170)
    ap.add_argument("--eval-limit", type=int, default=100)
    args = ap.parse_args()
    print(json.dumps(prepare(args.manifest, args.image_root, args.output, args.train_limit, args.eval_limit), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
