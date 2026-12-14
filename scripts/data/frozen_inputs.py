#!/usr/bin/env python3
"""Verify and safely unpack the checksummed paper auxiliary release asset."""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_rows(data: bytes) -> list[dict]:
    rows = [json.loads(line) for line in data.decode().splitlines() if line.strip()]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError('expected JSON objects')
    return rows


def verify_payloads(payloads: dict[str, bytes], metadata: dict, selection_path: Path,
                    manifest: Path | None = None) -> dict:
    expected = metadata['files']
    if set(payloads) != set(expected):
        raise ValueError('auxiliary file set does not match release metadata')
    for name, content in payloads.items():
        if digest(content) != expected[name]['sha256']:
            raise ValueError(f'checksum mismatch: {name}')
    selection_bytes = selection_path.read_bytes()
    if digest(selection_bytes) != metadata['selection_sha256']:
        raise ValueError('selection checksum mismatch')
    selection = [line.split('\t') for line in selection_bytes.decode().splitlines() if line]
    train = [row[0] for row in selection if row[1] == 'train']
    all_ids = [row[0] for row in selection]
    bank = json.loads(payloads['skill_bank.json'])
    raw = read_rows(payloads['raw_memory.jsonl'])
    cache = read_rows(payloads['representation_cache.jsonl'])
    skills = bank['skills']
    for name, rows in [('skill_bank.json', skills), ('raw_memory.jsonl', raw),
                       ('representation_cache.jsonl', cache)]:
        if len(rows) != expected[name]['records']:
            raise ValueError(f'record count mismatch: {name}')
    if bank['source_manifest_hash'] != metadata['source_manifest_sha256']:
        raise ValueError('Skill Bank source-manifest provenance mismatch')
    if [row['sample_id'] for row in raw] != train:
        raise ValueError('Raw-memory training membership or order mismatch')
    cache_ids = [row['sample_id'] for row in cache]
    if len(cache_ids) != len(set(cache_ids)) or set(cache_ids) != set(all_ids):
        raise ValueError('representation cache membership or uniqueness mismatch')
    cache_by_id = {row['sample_id']: row['visual_signature'] for row in cache}
    source_by_id = {row[0]: row[2] for row in selection}
    for row in raw:
        if row['split'] != 'train' or row['source_id'] != source_by_id[row['sample_id']]:
            raise ValueError('Raw-memory source coordinate mismatch')
        if row['visual_signature'] != cache_by_id[row['sample_id']]:
            raise ValueError('Raw-memory/cache representation mismatch')
    supports = {sid for skill in skills for sid in skill['support_sample_ids']}
    if not supports.issubset(set(train)):
        raise ValueError('Skill support includes a non-training question')
    if manifest is not None:
        rows = read_rows(manifest.read_bytes())
        if [row['sample_id'] for row in rows] != all_ids:
            raise ValueError('manifest IDs or order do not match release selection')
        by_id = {row['sample_id']: row for row in rows}
        for sid, split, _ in selection:
            if by_id[sid]['split'] != split:
                raise ValueError('manifest split mismatch')
        for row in raw:
            problem = by_id[row['sample_id']]
            if row['answer'] != problem['answer'] or row['image_path'] != problem['image_path']:
                raise ValueError('Raw-memory answer/image mismatch against manifest')
    return {'skills': len(skills), 'raw_records': len(raw), 'representations': len(cache),
            'unique_training_support_ids': len(supports), 'evaluation_support_overlap': 0,
            'manifest_checked': manifest is not None}


def unpack(archive: Path, output_dir: Path, metadata: dict, selection: Path,
           manifest: Path | None = None) -> dict:
    if digest(archive.read_bytes()) != metadata['archive_sha256']:
        raise ValueError('archive checksum mismatch')
    payloads = {}
    with tarfile.open(archive, 'r:gz') as stream:
        for member in stream.getmembers():
            if not member.isfile() or member.name not in metadata['files'] or member.name in payloads:
                raise ValueError('unexpected archive member')
            if member.size > 10_000_000:
                raise ValueError('archive member exceeds auxiliary input size limit')
            file = stream.extractfile(member)
            if file is None:
                raise ValueError('unreadable archive member')
            payloads[member.name] = file.read()
    result = verify_payloads(payloads, metadata, selection, manifest)
    # Validate everything before writing; refuse existing destinations.
    if output_dir.exists():
        raise ValueError('output directory already exists; use a new directory')
    output_dir.mkdir(parents=True)
    for name, content in payloads.items():
        (output_dir / name).write_bytes(content)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--archive', type=Path)
    source.add_argument('--assets-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    metadata = json.loads((ROOT / 'data/frozen_inputs.json').read_text())
    selection = ROOT / 'data/formal_selection.tsv'
    try:
        if args.archive:
            if args.output_dir is None:
                parser.error('--archive requires --output-dir')
            result = unpack(args.archive, args.output_dir, metadata, selection, args.manifest)
        else:
            payloads = {name: (args.assets_dir / name).read_bytes() for name in metadata['files']}
            result = verify_payloads(payloads, metadata, selection, args.manifest)
    except (ValueError, KeyError, OSError, tarfile.TarError) as error:
        parser.exit(1, f'Frozen input validation failed: {error}\n')
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
