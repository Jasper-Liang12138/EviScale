from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pcb_aha.adapters.task2 import load_manifest
from pcb_aha.config import AHAConfig
from pcb_aha.contracts import SourceHypothesis, AHAResult
from pcb_aha.pipeline import (
    _run_adjudication, attach_llm_call_stats, attach_report_metadata,
)
from pcb_aha.reporting import append_result_trace, summarize_results
from pcb_aha.vlm_client import OpenRouterVLM


def _rows(path: Path) -> Iterable[Dict[str, object]]:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay only CCEA Stage3 from locked Candidate Cards.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--trace-in", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace-out", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--model", default=AHAConfig().model)
    args = parser.parse_args()

    samples = {sample.sample_id: sample for sample in load_manifest(args.manifest)}
    selected = set(args.sample_id)
    client = OpenRouterVLM(model=args.model, image_root=args.image_root)
    config = AHAConfig(model=args.model)
    args.trace_out.parent.mkdir(parents=True, exist_ok=True)
    args.trace_out.write_text("", encoding="utf-8")
    results: List[AHAResult] = []
    for row in _rows(args.trace_in):
        sample_id = str(row.get("sample_id") or "")
        if selected and sample_id not in selected:
            continue
        sample = samples.get(sample_id)
        if sample is None:
            raise ValueError(f"trace sample not found in manifest: {sample_id}")
        raw_cards = row.get("hypotheses") if isinstance(row.get("hypotheses"), dict) else {}
        cards = {source: SourceHypothesis.from_payload(source, payload) for source, payload in raw_cards.items() if isinstance(payload, dict)}
        decision, adjudication = _run_adjudication(client, sample, cards, config)
        result = AHAResult(
            sample_id=sample_id,
            gold_answer=str(sample.answer).upper(),
            hypotheses=cards,
            decision=decision,
            admission=row.get("admission") if isinstance(row.get("admission"), dict) else {},
            adjudication=adjudication,
        )
        results.append(result)
        append_result_trace(args.trace_out, result)
    report = attach_report_metadata(
        attach_llm_call_stats(summarize_results(results), client)
    )
    report["replay_of"] = str(args.trace_in)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
