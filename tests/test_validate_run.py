import json
import subprocess
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/runtime/validate_run.py"


def success_row(sample_id="s1"):
    return {
        "sample_id": sample_id,
        "hypotheses": {"baseline": {}},
        "decision": {"final_answer": "A"},
    }


def write_run(
    tmp_path,
    *,
    status="COMPLETE",
    total=1,
    clean=True,
    builder=True,
    version="v6.0",
):
    (tmp_path / "config.resolved.yaml").write_text(
        f"eviscale_version: {version}\n"
        "ccea_version: v5.0-source-grounded-clause-v1\n"
    )
    (tmp_path / "status.json").write_text(json.dumps({"status": status}))
    (tmp_path / "report.json").write_text(json.dumps({
        "total": total,
        "completed": total,
        "requested_count": total,
        "skipped_count": 0,
        "infrastructure_failure_count": 0,
    }))
    (tmp_path / "trace.jsonl").write_text(
        json.dumps(success_row()) + "\n"
    )
    (tmp_path / "attempts.jsonl").write_text(
        json.dumps({"sample_id": "s1", "outcome": "SUCCESS"}) + "\n"
    )
    (tmp_path / "failures.jsonl").write_text("")
    (tmp_path / "run_segments.jsonl").write_text(
        json.dumps({"llm_calls": {}}) + "\n"
    )
    provenance = {"git_commit": "abc", "git_clean": clean}
    if builder:
        provenance.update({
            "skill_builder_id": "task2.simple_kimi_v1",
            "skill_builder_version": "simple_kimi_v1",
            "skill_bank_sha256": "deadbeef",
        })
    (tmp_path / "provenance.json").write_text(json.dumps(provenance))


def run_validator(path):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--run-dir", str(path)],
        text=True,
        capture_output=True,
    )


def test_valid_eviscale6_artifact_passes(tmp_path):
    write_run(tmp_path)
    result = run_validator(tmp_path)
    assert result.returncode == 0
    assert result.stdout.strip() == "VALID"


def test_incomplete_run_fails(tmp_path):
    write_run(tmp_path, status="COMPLETE_WITH_SKIPS")
    assert "run_not_complete" in run_validator(tmp_path).stderr


def test_dirty_source_fails(tmp_path):
    write_run(tmp_path, clean=False)
    assert "unversioned_or_dirty_source" in run_validator(tmp_path).stderr


def test_missing_builder_provenance_fails(tmp_path):
    write_run(tmp_path, builder=False)
    assert "missing_skill_bank_provenance" in run_validator(tmp_path).stderr


def test_report_trace_mismatch_fails(tmp_path):
    write_run(tmp_path, total=2)
    assert "report_trace_count_mismatch" in run_validator(tmp_path).stderr


def test_legacy_config_is_rejected(tmp_path):
    write_run(tmp_path, version="v5.0")
    assert "incompatible_config_version" in run_validator(tmp_path).stderr


def test_stale_skip_before_success_is_read_only_compatible(tmp_path):
    write_run(tmp_path)
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        json.dumps({"sample_id": "s1", "skipped": True}) + "\n"
        + json.dumps(success_row()) + "\n"
    )

    assert run_validator(tmp_path).returncode == 0
