#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_ccea_dual_axis import load_jsonl, source_subsets, summarize_subset, write_reports


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = source_subsets()
    summaries = {}
    for item in manifest:
        path = args.out_dir / "subset_traces" / f"{item['subset_id']}.jsonl"
        summaries[item["subset_id"]] = summarize_subset(load_jsonl(path))
    result = write_reports(args.out_dir, manifest, summaries)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
