from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "experiments" / "manifest.json"


EXPECTED_EXPERIMENTS = {
    "eviscale_eval100",
    "main_method_comparison",
    "evidence_duplication_fusion",
    "source_admission_gate",
    "ccea_dual_axis",
    "evidence_sharing",
    "mixed_all_evidence_comparison",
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
        assert item["status"] in {"formal", "ablation", "baseline"}
        assert item["claim"]
        assert item["input_manifest"]
        assert item["model"]
        assert item["command"]
        assert item["expected_output"]
        assert item["reported_metrics"]
        assert (ROOT / item["code_dir"]).is_dir()
        for path in item["guides"] + item["configs"] + item["commands"]:
            assert (ROOT / path).exists()


def test_root_readme_contains_delivery_provenance() -> None:
    root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    experiment_readme = (ROOT / "experiments" / "README.md").read_text(
        encoding="utf-8"
    )

    assert "## Provenance" in root_readme
    assert "## External Inputs" in root_readme
    assert "## Generated Outputs" in root_readme
    assert "## Provenance" not in experiment_readme
    assert "PROVENANCE.md" not in root_readme
    assert not (ROOT / "experiments" / "PROVENANCE.md").exists()
