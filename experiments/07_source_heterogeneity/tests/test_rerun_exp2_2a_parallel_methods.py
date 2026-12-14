from __future__ import annotations

from scripts.analysis.rerun_exp2_2a_abc_multiseed import build_seed_runs
from scripts.analysis.rerun_exp2_2a_parallel_methods import (
    METHODS,
    _read_status_stable,
    _select_seed_runs,
    build_method_specs,
)


def test_three_methods_are_independent_jobs() -> None:
    assert METHODS == ("direct_repeat", "prompt_diverse", "aha_sources")


def test_all_candidates_within_a_method_share_the_run_seed() -> None:
    for seed in (13, 37, 71, 101, 131):
        direct = build_method_specs("direct_repeat", seed)
        diverse = build_method_specs("prompt_diverse", seed)
        assert set(direct) == {"D1", "D2", "D3"}
        assert set(diverse) == {"P1", "P2", "P3"}
        assert {spec.seed for spec in direct.values()} == {seed}
        assert {spec.seed for spec in diverse.values()} == {seed}


def test_eviscale_sources_share_seed_and_change_between_runs() -> None:
    runs = build_seed_runs({
        "abc_multiseed": {"seed_pool": [13, 37, 71, 101, 131]}
    })

    assert [run["seed"] for run in runs] == [13, 37, 71, 101, 131]
    for run in runs:
        assert run["source_seeds"] == {
            "baseline": run["seed"],
            "raw": run["seed"],
            "skill": run["seed"],
        }


def test_status_reader_tolerates_in_progress_empty_file(tmp_path) -> None:
    status_path = tmp_path / "status.json"
    status_path.write_text("", encoding="utf-8")

    assert _read_status_stable(status_path) == {"status": "UPDATING"}


def test_seed_worker_selects_exactly_one_configured_seed() -> None:
    runs = build_seed_runs({
        "abc_multiseed": {"seed_pool": [213, 313, 413, 613, 713]}
    })

    selected = _select_seed_runs(runs, 613)

    assert [run["seed"] for run in selected] == [613]
