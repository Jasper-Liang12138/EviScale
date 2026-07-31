from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_readme_uses_eviscale_public_pipeline():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "EviScale" in text
    assert "Source-Gated Exploration" in text
    assert "Shared Atomic Evidence Construction and Auditing" in text
    assert "Candidate-Closed Arbitration" in text


def test_architecture_uses_canonical_public_stage_names():
    text = (ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    for legacy_heading in ("EA Barrier", "SHG Barrier", "CCEA"):
        assert legacy_heading not in text
