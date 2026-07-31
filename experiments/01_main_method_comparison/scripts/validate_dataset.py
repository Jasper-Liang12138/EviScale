#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eviscale_repro.common.data import load_samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a local PCB-Bench CQ split.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--allow-synthetic", action="store_true")
    args = parser.parse_args()
    samples = load_samples(args.dataset, args.image_root)
    if args.allow_synthetic:
        if any(sample.split != "synthetic" for sample in samples):
            parser.error("--allow-synthetic accepts only synthetic rows")
    elif len(samples) != 100 or {sample.split for sample in samples} != {"val", "test"}:
        parser.error("formal validation requires exactly 100 val/test samples")
    digest = hashlib.sha256(
        "\n".join(sample.sample_id for sample in samples).encode("utf-8")
    ).hexdigest()
    print(f"Dataset valid: {len(samples)} unique samples; sample_ids_sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
