import sys
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parents[1] / "scripts" / "aha"
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

import json

import pytest

from model_matrix import (
    MODEL_EXPERIMENTS,
    process_environment,
    summarize_artifact,
)


def test_proxy_is_applied_only_to_required_models():
    base = {
        "OPENROUTER_API_KEY": "secret",
        "HTTPS_PROXY": "http://unrelated-proxy:8080",
        "ALL_PROXY": "http://unrelated-proxy:8080",
    }
    for experiment in MODEL_EXPERIMENTS:
        environment = process_environment(
            experiment,
            proxy_url="http://127.0.0.1:17897",
            base=base,
        )
        if experiment.proxy_required:
            assert environment["HTTPS_PROXY"] == "http://127.0.0.1:17897"
            assert environment["ALL_PROXY"] == "http://127.0.0.1:17897"
        else:
            assert "HTTPS_PROXY" not in environment
            assert "ALL_PROXY" not in environment


def test_proxy_required_model_rejects_missing_proxy():
    experiment = next(row for row in MODEL_EXPERIMENTS if row.proxy_required)
    with pytest.raises(ValueError, match="requires --proxy-url"):
        process_environment(experiment, proxy_url=None, base={})


def test_live_summary_rebuilds_metrics_from_trace(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    rows = [
        {
            "sample_id": "s1",
            "gold_answer": {"answer_id": "B"},
            "hypotheses": {
                "baseline": {"locked_answer": {"answer_id": "A"}},
                "raw": {"locked_answer": {"answer_id": "B"}},
                "skill": {"locked_answer": None},
            },
            "decision": {"final_answer": "B", "status": "RESOLVED_BY_EVIDENCE"},
            "adjudication": {
                "audit_loop": {"retry_triggered": False},
                "clause_verdicts": {
                    "c1": {"truth": "NEI", "nei_reason": "SCHEMA_DOWNGRADE"}
                },
            },
        }
    ]
    (run_dir / "trace.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n{partial",
        encoding="utf-8",
    )
    (run_dir / "attempts.jsonl").write_text(
        json.dumps({"sample_id": "s1", "outcome": "SUCCESS", "pass_index": 1}) + "\n",
        encoding="utf-8",
    )
    (run_dir / "status.json").write_text('{"status":"RUNNING"}', encoding="utf-8")

    metrics = summarize_artifact(run_dir)

    assert metrics["completed"] == 1
    assert metrics["strict_correct"] == 1
    assert metrics["oracle_correct"] == 1
    assert metrics["source_correct"] == {"baseline": 0, "raw": 1, "skill": 0}
    assert metrics["evidence_resolved"] == 1
    assert metrics["schema_downgrades"] == 1
