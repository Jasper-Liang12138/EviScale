#!/usr/bin/env python3
import argparse, json
from pathlib import Path

from stage3_common import latest_by_sample, read_jsonl

ap=argparse.ArgumentParser()
ap.add_argument('--root', type=Path, default=Path('runs/stage3_compare_v42'))
args=ap.parse_args()
for phase in ('pilot','full'):
    for run in ('run1','run2','run3'):
        for arm in ('ccea','chateval','reconcile'):
            path=args.root/phase/run/arm/'trace.jsonl'
            if not path.exists(): continue
            rows=list(latest_by_sample(read_jsonl(path)).values())
            ok=[r for r in rows if r.get('status')=='ok']
            acc=sum(bool(r.get('correct')) for r in ok)/len(ok) if ok else 0
            calls=sum(float(r.get('logical_calls',0)) for r in ok)/len(ok) if ok else 0
            latency=sum(float(r.get('latency_s',0)) for r in ok)/len(ok) if ok else 0
            print(f'{phase:5s} {run} {arm:9s} {len(ok):3d} ok/{len(rows):3d} seen acc={acc:.2%} calls={calls:.2f} latency={latency:.1f}s')
