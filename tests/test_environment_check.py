"""Preflight must agree with the runtime's credentials and path rules."""
import importlib.util
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('environment_check', ROOT / 'scripts/runtime/check_environment.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_empty_paths_and_unsupported_key_fail(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv('OPENROUTER_API_KEY', raising=False)
    monkeypatch.setenv('PCB_CAPTIONER_API_KEY', 'not-used-by-runtime')
    config = tmp_path / 'config.yaml'
    config.write_text('paths: {}\n')
    assert module.main(['--config', str(config)]) == 1
    checks = json.loads(capsys.readouterr().out)
    assert checks['openrouter_key'] is False
    assert checks['image_root'] is False
    assert checks['signature_cache'] is False


def test_relative_paths_resolve_from_repo_root(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('OPENROUTER_API_KEY', 'synthetic-test-key')
    monkeypatch.chdir(tmp_path)
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump({'paths': {
        'manifest': 'data/formal_selection.tsv',
        'skill_bank': 'data/checksums.json',
        'signature_cache': 'data/pcb_bench_source.json',
        'image_root': 'data',
    }}))
    assert module.main(['--config', str(config)]) == 0
    assert all(json.loads(capsys.readouterr().out).values())
