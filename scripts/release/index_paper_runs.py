#!/usr/bin/env python3
"""Export a text-free, checksummed inventory of the historical EviScale runs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

MODELS = {'qwen30': 'qwen/qwen3-vl-30b-a3b-instruct', 'qwen8': 'qwen/qwen3-vl-8b-instruct',
          'gpt5nano': 'openai/gpt-5-nano', 'gemini': 'google/gemini-2.5-flash-lite'}
SEEDS = [213, 313, 413, 613, 713]


def inventory(root: Path, source_index: Path) -> dict:
    entries = json.loads(source_index.read_text())
    expected = {entry['local']: entry['sha256'] for entry in entries}
    rows = []
    for model, model_id in MODELS.items():
        for seed in SEEDS:
            hashes = {}
            for name in ['report.json', 'trace.jsonl']:
                relative = f'raw/{model}/seed_{seed}/{name}'
                data = (root / relative).read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                if digest != expected[relative]:
                    raise ValueError(f'archived source checksum mismatch: {relative}')
                hashes[name] = digest
            report = json.loads((root / f'raw/{model}/seed_{seed}/report.json').read_text())
            n, k = int(report['total']), int(report['ccea_correct'])
            if not (0 <= k <= n <= 100) or abs(report['ccea_accuracy'] - k / n) > 1e-10:
                raise ValueError('report accuracy/count mismatch')
            rows.append({'model': model_id, 'seed': seed, 'requested': 100, 'scored': n,
                         'correct': k, 'candidate_oracle_correct': report['candidate_oracle_correct'],
                         'accuracy_scored': k/n, 'accuracy_requested': k/100,
                         'trace_sha256': hashes['trace.jsonl'], 'report_sha256': hashes['report.json']})
    return {'schema_version': 1, 'scope': 'Historical original EviScale runs only; not later failed-item retries or baseline runs.',
            'note': 'Missing/incomplete requests count as incorrect in accuracy_requested. accuracy_scored retains the historical report denominator.',
            'source_index_sha256': hashlib.sha256(source_index.read_bytes()).hexdigest(), 'runs': rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--source-index', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = inventory(args.root, args.source_index)
    args.output.write_text(json.dumps(data, indent=2) + '\n')
    print(f'Indexed {len(data["runs"])} historical EviScale runs; no question text exported.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
