#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eviscale_repro.common.client import OpenRouterClient
from eviscale_repro.common.config import expand_matrix, load_release_config
from eviscale_repro.common.data import load_samples
from eviscale_repro.methods import get_method
from eviscale_repro.runner import run_job, sha256_files


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one explicit reproduction job.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--method", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_release_config(args.root)
    jobs = {
        (job.method_id, job.model_key, job.seed): job for job in expand_matrix(config)
    }
    try:
        job = jobs[(args.method, args.model, args.seed)]
    except KeyError:
        parser.error("method/model/seed is not in the frozen matrix")
    if args.dry_run:
        print(json.dumps(job.__dict__, indent=2))
        return 0
    samples = load_samples(args.dataset, args.image_root)
    if len(samples) != 100:
        parser.error("formal execution requires exactly 100 validated samples")
    if job.method_id == "eviscale":
        parser.error(
            "EviScale is executed through the repository core entry point documented "
            "in docs/RUNNING_GUIDE.md because it also requires the frozen Skill Bank"
        )
    model = config.model(job.model_key)
    client = OpenRouterClient(
        model=job.model_id,
        request_overrides=model.request,
    )
    dataset_digest = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    config_digest = sha256_files(
        [args.root / "configs" / "models.yaml", args.root / "configs" / "experiments.yaml"]
    )
    report = run_job(
        job=job,
        samples=samples,
        output_root=args.output_root,
        dataset_digest=dataset_digest,
        config_digest=config_digest,
        client=client,
        method=get_method(job.method_id),
        resume=args.resume,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
