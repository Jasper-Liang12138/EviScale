#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_ROOT = Path(__file__).resolve().parent
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from model_matrix import MODEL_EXPERIMENTS, summarize_artifact


def _rate(value: int, total: int) -> str:
    return f"{value / total:.2%} ({value}/{total})" if total else "--"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Show live metrics for the Eval100 model matrix.")
    parser.add_argument("--artifact-root", type=Path, default=Path("/work/home/PCB_AHA/artifacts"))
    parser.add_argument("--tier", default="staging")
    parser.add_argument("--expected", type=int, default=100)
    args = parser.parse_args(argv)

    for experiment in MODEL_EXPERIMENTS:
        run_dir = args.artifact_root / args.tier / experiment.run_id
        metrics = summarize_artifact(run_dir, expected=args.expected)
        completed = metrics["completed"]
        print(f"[{experiment.label}] {metrics['status']}  {completed}/{metrics['expected']}")
        print(f"  Strict:   {_rate(metrics['strict_correct'], completed)}")
        print(f"  Oracle:   {_rate(metrics['oracle_correct'], completed)}")
        for source in ("baseline", "raw", "skill"):
            print(
                f"  {source.capitalize():<9}{_rate(metrics['source_correct'][source], completed)} "
                f"active={metrics['source_active'][source]}"
            )
        print(
            "  Decisions: "
            f"evidence={metrics['evidence_resolved']} "
            f"forced={metrics['forced_choice']} "
            f"contrastive={metrics['contrastive']}"
        )
        print(
            "  Audit/schema: "
            f"triggers={metrics['audit_triggers']} "
            f"recoveries={metrics['audit_recoveries']} "
            f"downgrades={metrics['schema_downgrades']}"
        )
        print(
            "  Runtime: "
            f"failures={metrics['attempt_failures']} "
            f"retries={metrics['retry_attempts']} "
            f"skipped={metrics['skipped']}"
        )
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
