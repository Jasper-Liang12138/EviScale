from __future__ import annotations

from pathlib import Path

from eviscale_repro.common.config import expand_matrix, load_release_config


ROOT = Path(__file__).resolve().parents[1]


def test_standard_matrix_contains_exactly_100_unique_jobs() -> None:
    jobs = expand_matrix(load_release_config(ROOT))

    assert len(jobs) == 100
    assert len({job.job_id for job in jobs}) == 100
    assert len({(job.method_id, job.model_id, job.seed) for job in jobs}) == 100


def test_matrix_order_and_job_ids_are_deterministic() -> None:
    config = load_release_config(ROOT)
    first = expand_matrix(config)
    second = expand_matrix(config)

    assert first == second
    assert first[0].job_id == (
        "graph_of_thoughts--qwen3-vl-30b-a3b-instruct--seed213"
    )
    assert first[-1].job_id == (
        "eviscale--gemini-2.5-flash-lite--seed713"
    )
