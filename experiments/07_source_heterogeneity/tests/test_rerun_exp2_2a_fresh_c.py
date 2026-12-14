from __future__ import annotations

import json
from pathlib import Path

import yaml
import pytest

from scripts.analysis.rerun_exp2_2a_fresh_c import (
    _load_problem_sets,
    final_round_context,
    reconstruct_admission,
)


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = EXPERIMENT_ROOT / "configs/analysis/task2_exp2_2a_source_heterogeneity.yaml"
CORE_CONFIG = EXPERIMENT_ROOT / "configs/formal/task2_eviscale_core_v6_eval100.yaml"


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_final_round_context_uses_previous_invalid_audits() -> None:
    trace = {
        "admission": {"audit_feedback": {"round": 2}},
        "adjudication": {
            "audit_rounds": [
                {"invalid_audits": [{"answer_id": "A"}]},
                {"excluded_answers": ["A", "C"], "invalid_audits": []},
            ]
        },
    }

    feedback, excluded = final_round_context(trace)

    assert excluded == {"A", "C"}
    assert feedback == {
        "round": 2,
        "invalidity_audits": [{"answer_id": "A"}],
    }


def test_reconstructs_frozen_admission_for_all_eval_samples() -> None:
    analysis = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    core = yaml.safe_load(CORE_CONFIG.read_text(encoding="utf-8"))
    required_paths = [
        Path(analysis["paths"]["source_trace"]),
        Path(core["paths"]["manifest"]),
    ]
    unavailable = [str(path) for path in required_paths if not path.is_file()]
    if unavailable:
        pytest.skip("requires external Task2 inputs: " + ", ".join(unavailable))
    evaluation, problems_by_id = _load_problem_sets(analysis, core)
    source_rows = _rows(Path(analysis["paths"]["source_trace"]))

    assert len(evaluation) == len(source_rows) == 100
    assert [problem.sample_id for problem in evaluation] == [row["sample_id"] for row in source_rows]

    audited = 0
    for row in source_rows:
        frozen = row["admission"]
        admission = reconstruct_admission(frozen, problems_by_id)
        assert len(admission.raw_experiences) == len(frozen.get("raw_experiences", []))
        assert len(admission.admitted_skills) == len(frozen.get("admitted_skills", []))
        feedback, excluded = final_round_context(row)
        rounds = row["adjudication"].get("audit_rounds", [])
        if len(rounds) > 1:
            audited += 1
            assert excluded == set(rounds[-1].get("excluded_answers", []))
            assert feedback["invalidity_audits"] == rounds[-2].get("invalid_audits", [])

    assert audited == 4
