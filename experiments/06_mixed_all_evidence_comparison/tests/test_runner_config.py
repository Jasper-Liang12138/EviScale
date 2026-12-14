import importlib.util
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = ROOT / "scripts" / "runtime" / "run_mixed_all_evidence.py"
SPEC = importlib.util.spec_from_file_location("mixed_all_evidence_runner", RUNNER_PATH)
runner = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(runner)


def test_output_root_is_portable(tmp_path: Path):
    run_dir = runner._resolve_run_dir({
        "artifact_root": str(tmp_path),
        "run_id": "mixed-all-evidence-qwen30-seed213",
    })
    assert run_dir == tmp_path / "mixed-all-evidence-qwen30-seed213"


def test_resume_identity_covers_model_seed_and_source():
    expected = {
        "run_id": "job",
        "config_sha256": "config",
        "git_commit": "commit",
        "model": "model",
        "provider": "provider",
        "allow_fallbacks": False,
        "base_seed": 213,
        "source_trace_sha256": "trace",
        "source_contract_sha256": "contract",
    }
    runner._validate_resume_identity(expected, expected)
    for key in expected:
        with pytest.raises(ValueError, match=f"resume {key} mismatch"):
            runner._validate_resume_identity(expected, {**expected, key: "different"})


def test_matrix_is_four_models_by_five_seeds():
    matrix = yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text())
    assert len(matrix["models"]) == 4
    assert len(matrix["seeds"]) == 5
    assert matrix["method"] == "mixed_all_evidence"
    assert matrix["expected_jobs"] == 20
