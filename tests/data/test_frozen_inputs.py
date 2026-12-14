"""Release assets must be authenticated before any files are extracted."""
import gzip
import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('frozen_inputs', Path(__file__).resolve().parents[2] / 'scripts/data/frozen_inputs.py')
frozen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)


def fixture(tmp_path):
    selection = tmp_path / 'selection.tsv'
    selection.write_text('train-1\ttrain\tcomponent:1\neval-1\ttest\tcomponent:2\n')
    raw = [{'sample_id': 'train-1', 'split': 'train', 'source_id': 'component:1',
            'answer': 'A', 'image_path': 'train.png', 'visual_signature': {'pin_count': '3'}}]
    cache = [{'sample_id': 'eval-1', 'visual_signature': {}},
             {'sample_id': 'train-1', 'visual_signature': {'pin_count': '3'}}]
    bank = {'source_manifest_hash': 'source-digest', 'skills': [{'support_sample_ids': ['train-1']}]}
    payloads = {'skill_bank.json': json.dumps(bank).encode(),
                'raw_memory.jsonl': json.dumps(raw[0]).encode(),
                'representation_cache.jsonl': b'\n'.join(json.dumps(row).encode() for row in cache)}
    metadata = {'selection_sha256': frozen.digest(selection.read_bytes()),
                'source_manifest_sha256': 'source-digest', 'files': {
                    name: {'sha256': frozen.digest(data), 'records': count}
                    for (name, data), count in zip(payloads.items(), [1, 1, 2])}}
    return selection, payloads, metadata


def test_membership_is_independent_of_cache_order(tmp_path):
    selection, payloads, metadata = fixture(tmp_path)
    result = frozen.verify_payloads(payloads, metadata, selection)
    assert result['evaluation_support_overlap'] == 0
    assert result['representations'] == 2


def test_evaluation_support_is_rejected_even_when_checksum_matches(tmp_path):
    selection, payloads, metadata = fixture(tmp_path)
    payloads['skill_bank.json'] = json.dumps({'source_manifest_hash': 'source-digest',
        'skills': [{'support_sample_ids': ['eval-1']}]}).encode()
    metadata['files']['skill_bank.json']['sha256'] = frozen.digest(payloads['skill_bank.json'])
    with pytest.raises(ValueError, match='non-training'):
        frozen.verify_payloads(payloads, metadata, selection)


def test_changed_file_fails_checksum(tmp_path):
    selection, payloads, metadata = fixture(tmp_path)
    payloads['skill_bank.json'] += b' '
    with pytest.raises(ValueError, match='checksum'):
        frozen.verify_payloads(payloads, metadata, selection)


def test_archive_path_traversal_rejected_before_writing(tmp_path):
    selection, payloads, metadata = fixture(tmp_path)
    archive = tmp_path / 'bad.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        info = tarfile.TarInfo('../outside.json'); info.size = 2
        tar.addfile(info, io.BytesIO(b'{}'))
    metadata['archive_sha256'] = frozen.digest(archive.read_bytes())
    output = tmp_path / 'output'
    with pytest.raises(ValueError, match='unexpected archive member'):
        frozen.unpack(archive, output, metadata, selection)
    assert not output.exists()
    assert not (tmp_path / 'outside.json').exists()


def test_manifest_raw_answer_mismatch_is_rejected(tmp_path):
    selection, payloads, metadata = fixture(tmp_path)
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text('\n'.join(json.dumps(row) for row in [
        {'sample_id': 'train-1', 'split': 'train', 'answer': 'B', 'image_path': 'train.png'},
        {'sample_id': 'eval-1', 'split': 'test', 'answer': 'A', 'image_path': 'eval.png'}]))
    with pytest.raises(ValueError, match='answer/image mismatch'):
        frozen.verify_payloads(payloads, metadata, selection, manifest)
