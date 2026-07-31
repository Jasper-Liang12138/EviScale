#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eviscale_repro.common.config import expand_matrix, load_release_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Expand the no-cost experiment matrix.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    jobs = expand_matrix(load_release_config(args.root))
    if args.json:
        print(
            json.dumps(
                [
                    {
                        "job_id": job.job_id,
                        "method_id": job.method_id,
                        "model_id": job.model_id,
                        "seed": job.seed,
                    }
                    for job in jobs
                ],
                indent=2,
            )
        )
    else:
        print(f"Planned {len(jobs)} unique jobs (4 models × 5 methods × 5 seeds).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
