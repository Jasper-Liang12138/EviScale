from __future__ import annotations

from scripts.analysis.rerun_exp2_2a_abc_multiseed import (
    TASK_ORDER,
    _build_methods,
    _core_with_seeds,
    build_direct_specs,
    build_seed_runs,
)


def test_five_seed_schedule_uses_one_shared_seed_per_run() -> None:
    runs = build_seed_runs({
        "abc_multiseed": {"seed_pool": [13, 37, 71, 101, 131]}
    })

    assert len(runs) == 5
    assert [run["seed"] for run in runs] == [13, 37, 71, 101, 131]
    for run in runs:
        assert run["slot_seeds"] == [run["seed"]] * 3
        assert set(run["source_seeds"].values()) == {run["seed"]}


def test_direct_plan_reuses_identical_d1_and_p1_request() -> None:
    seed_run = build_seed_runs({})[0]
    specs = build_direct_specs(seed_run)

    assert set(specs) == {"D1_P1", "D2", "D3", "P2", "P3"}
    assert "P1" not in specs
    assert specs["D1_P1"].seed == 13
    assert specs["D2"].seed == 13
    assert specs["D3"].seed == 13
    assert specs["P2"].seed == 13
    assert specs["P3"].seed == 13
    assert specs["P2"].protocol == "structural"
    assert specs["P3"].protocol == "skeptical"


def test_shared_request_populates_both_methods() -> None:
    results = {
        task: {"status": "SUCCESS", "answer": task}
        for task in TASK_ORDER
    }

    methods = _build_methods(results)

    assert methods["direct_repeat"]["D1"] == "D1_P1"
    assert methods["prompt_diverse"]["P1"] == "D1_P1"
    assert methods["aha_sources"] == {
        "Baseline": "C_Baseline",
        "Raw": "C_Raw",
        "Skill": "C_Skill",
    }


def test_experiment_overrides_only_shg_seeds_and_inflight_limit() -> None:
    core = {
        "sampling": {
            "baseline_shg": {"temperature": 0.8, "top_p": 0.95, "seed": 13},
            "raw_shg": {"temperature": 0.8, "top_p": 0.95, "seed": 37},
            "skill_shg": {"temperature": 0.8, "top_p": 0.95, "seed": 71},
            "clause_verifier": {"temperature": 0.0, "top_p": 1.0, "seed": 13},
        },
        "concurrency": {"max_inflight_vlm_calls": 4, "shg_workers": 3},
    }

    updated = _core_with_seeds(
        core,
        {"baseline": 101, "raw": 131, "skill": 13},
        max_inflight=8,
    )

    assert updated["sampling"]["baseline_shg"]["seed"] == 101
    assert updated["sampling"]["raw_shg"]["seed"] == 131
    assert updated["sampling"]["skill_shg"]["seed"] == 13
    assert updated["sampling"]["clause_verifier"]["seed"] == 13
    assert updated["concurrency"]["max_inflight_vlm_calls"] == 8
    assert core["concurrency"]["max_inflight_vlm_calls"] == 4
