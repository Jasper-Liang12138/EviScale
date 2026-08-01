import importlib.util
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


validator = _load("mixed_all_evidence_matrix_validator", SCRIPTS / "validate_matrix.py")
matrix_runner = _load("mixed_all_evidence_matrix_runner", SCRIPTS / "run_matrix.py")


def test_frozen_matrix_contains_four_non_thinking_models_and_five_seeds():
    matrix = yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text())
    jobs = validator.validate_matrix(matrix)

    assert len(jobs) == 20
    assert {job.seed for job in jobs} == {213, 313, 413, 613, 713}
    assert len({job.model_key for job in jobs}) == 4
    assert all("thinking" not in job.model.lower() for job in jobs)


def test_matrix_validator_rejects_thinking_model():
    matrix = yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text())
    matrix["models"][0]["model"] = "qwen/qwen3-vl-235b-a22b-thinking"

    with pytest.raises(ValueError, match="Thinking models are not part"):
        validator.validate_matrix(matrix)


def test_matrix_runner_requires_exactly_one_config_per_job(tmp_path: Path):
    matrix = yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text())
    jobs = validator.validate_matrix(matrix)
    first = jobs[0]
    config = {
        "model": first.model,
        "provider": first.provider,
        "base_seed": first.seed,
        "sampling": {"seed": first.seed},
    }
    (tmp_path / f"{first.model_key}-seed{first.seed}.yaml").write_text(
        yaml.safe_dump(config), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="missing job configs"):
        matrix_runner.resolve_job_configs(jobs, tmp_path)


def test_matrix_runner_returns_stable_model_then_seed_order(tmp_path: Path):
    matrix = yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text())
    jobs = validator.validate_matrix(matrix)
    for job in jobs:
        config = {
            "model": job.model,
            "provider": job.provider,
            "base_seed": job.seed,
            "sampling": {"seed": job.seed},
        }
        (tmp_path / f"{job.model_key}-seed{job.seed}.yaml").write_text(
            yaml.safe_dump(config), encoding="utf-8"
        )

    resolved = matrix_runner.resolve_job_configs(jobs, tmp_path)

    assert [path.name for path in resolved] == [
        f"{job.model_key}-seed{job.seed}.yaml" for job in jobs
    ]
