#!/usr/bin/env python3
"""Compare historical and reconstructed inputs without emitting question text."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def compare(original: Path, reconstructed: Path) -> dict:
    original_bytes, rebuilt_bytes = original.read_bytes(), reconstructed.read_bytes()
    left = [json.loads(line) for line in original_bytes.decode().splitlines() if line.strip()]
    right = [json.loads(line) for line in rebuilt_bytes.decode().splitlines() if line.strip()]
    ids_left, ids_right = ([row['sample_id'] for row in rows] for rows in [left, right])
    if len(set(ids_left)) != len(ids_left) or len(set(ids_right)) != len(ids_right):
        raise ValueError('duplicate sample IDs')
    right_by_id = {row['sample_id']: row for row in right}
    differences = Counter()
    for row in left:
        other = right_by_id.get(row['sample_id'])
        if other is None:
            continue
        for field in row.keys() | other.keys():
            if row.get(field) != other.get(field):
                differences[field] += 1
    membership_equal = set(ids_left) == set(ids_right)
    order_equal = ids_left == ids_right
    return {'original_sha256': hashlib.sha256(original_bytes).hexdigest(),
            'reconstructed_sha256': hashlib.sha256(rebuilt_bytes).hexdigest(),
            'original_records': len(left), 'reconstructed_records': len(right),
            'membership_equal': membership_equal, 'order_equal': order_equal,
            'differing_fields': dict(sorted(differences.items())),
            'identical_except_metadata': membership_equal and order_equal and
                not (differences.keys() - {'metadata'})}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--reconstructed', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = compare(args.original, args.reconstructed)
    text = json.dumps(report, indent=2) + '\n'
    if args.output:
        args.output.write_text(text)
    print(text, end='')
    return int(not report['identical_except_metadata'])


if __name__ == '__main__':
    raise SystemExit(main())
