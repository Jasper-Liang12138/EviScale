from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


SOURCES = (("Baseline", "baseline"), ("Raw", "raw"), ("Skill", "skill"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def answer_id(hypothesis: Any) -> str | None:
    if not isinstance(hypothesis, Mapping) or hypothesis.get("abstain"):
        return None
    answer = hypothesis.get("locked_answer")
    if not isinstance(answer, Mapping):
        return None
    value = answer.get("answer_id") or answer.get("option_id")
    normalized = str(value or "").strip().upper()
    return normalized or None


def gold_id(row: Mapping[str, Any]) -> str:
    answer = row.get("gold_answer")
    if not isinstance(answer, Mapping):
        raise ValueError(f"{row.get('sample_id')}: missing gold_answer")
    value = answer.get("answer_id") or answer.get("option_id")
    normalized = str(value or "").strip().upper()
    if not normalized:
        raise ValueError(f"{row.get('sample_id')}: empty gold answer")
    return normalized


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def materialize(config: Mapping[str, Any]) -> dict[str, Any]:
    settings = config.get("abc_multiseed") or {}
    seeds = [int(value) for value in settings.get("seed_pool", [])]
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("abc_multiseed.seed_pool must contain five distinct seeds")
    trace_paths = config.get("frozen_eviscale_traces") or {}
    artifact_dir = Path(config["paths"]["artifact_dir"])
    method_root = artifact_dir / "fresh_abc_parallel_methods" / "methods" / "aha_sources"
    reference_order: list[str] | None = None
    reference_gold: dict[str, str] | None = None
    manifest = []
    for run_index, seed in enumerate(seeds, start=1):
        trace_path = Path(str(trace_paths.get(seed) or trace_paths.get(str(seed)) or ""))
        if not trace_path.is_file():
            raise FileNotFoundError(f"seed {seed}: frozen trace not found: {trace_path}")
        rows = read_jsonl(trace_path)
        sample_order = [str(row.get("sample_id") or "") for row in rows]
        if len(rows) != 100 or len(set(sample_order)) != 100 or "" in sample_order:
            raise ValueError(f"seed {seed}: expected 100 unique canonical rows")
        gold = {str(row["sample_id"]): gold_id(row) for row in rows}
        if reference_order is None:
            reference_order = sample_order
            reference_gold = gold
        elif set(sample_order) != set(reference_order) or gold != reference_gold:
            raise ValueError(f"seed {seed}: sample set or gold differs from first seed")
        run_id = f"r{run_index}_seed{seed}"
        trace_sha256 = sha256(trace_path)
        candidates = []
        for row in rows:
            hypotheses = row.get("hypotheses")
            if not isinstance(hypotheses, Mapping):
                raise ValueError(f"seed {seed} {row['sample_id']}: missing hypotheses")
            candidates.append({
                "sample_id": row["sample_id"],
                "run_id": run_id,
                "seed": seed,
                "answers": {
                    slot: answer_id(hypotheses.get(source))
                    for slot, source in SOURCES
                },
                "frozen_trace_sha256": trace_sha256,
            })
        run_dir = method_root / "runs" / run_id
        write_jsonl(run_dir / "candidates.jsonl", candidates)
        write_jsonl(run_dir / "failures.jsonl", [])
        manifest.append({
            "run_index": run_index,
            "run_id": run_id,
            "seed": seed,
            "source_trace": str(trace_path),
            "source_trace_sha256": trace_sha256,
            "sample_count": len(candidates),
        })
    write_json(method_root / "seed_manifest.json", {
        "method": "aha_sources",
        "mode": "frozen_multiseed_trace",
        "runs": manifest,
    })
    status = {
        "status": "COMPLETE",
        "method": "aha_sources",
        "mode": "frozen_multiseed_trace",
        "completed_sample_runs": 500,
        "total_sample_runs": 500,
        "failed": 0,
        "llm_calls": {},
    }
    write_json(method_root / "status.json", status)
    write_jsonl(method_root / "failures.jsonl", [])
    return status


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Materialize EviScale candidate slots from five canonical traces"
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("config must be an object")
    print(json.dumps(materialize(config), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
