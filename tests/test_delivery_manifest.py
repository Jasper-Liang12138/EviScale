from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "experiments" / "manifest.json"


EXPECTED_EXPERIMENTS = {
    "eviscale_eval100",
    "ccea_dual_axis",
    "evidence_sharing",
    "eviscale_core_mechanisms",
    "source_heterogeneity",
}


def test_delivery_manifest_registers_every_retained_paper_experiment() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    assert manifest["schema_version"] == 1
    experiments = manifest["experiments"]
    assert {item["id"] for item in experiments} == EXPECTED_EXPERIMENTS

    for item in experiments:
        assert item["include_in_supplement"] is True
        assert item["status"] in {"formal", "ablation"}
        assert item["claim"]
        assert item["input_manifest"]
        assert item["model"]
        assert item["command"]
        assert item["expected_output"]
        assert item["reported_metrics"]
        assert (ROOT / item["code_dir"]).is_dir()
        for path in item["guides"] + item["configs"] + item["commands"]:
            assert (ROOT / path).exists()


def test_experiment_readme_contains_inline_provenance() -> None:
    readme = (ROOT / "experiments" / "README.md").read_text(encoding="utf-8")

    assert "## Provenance" in readme
    assert "## External Inputs" in readme
    assert "## Generated Outputs" in readme
    assert "PROVENANCE.md" not in readme
    assert not (ROOT / "experiments" / "PROVENANCE.md").exists()
