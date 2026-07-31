from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_public_package_is_eviscale():
    assert (ROOT / "eviscale").is_dir()
    legacy_package = ROOT / "pcb_aha"
    assert not legacy_package.exists()
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'name = "eviscale"' in pyproject
    assert 'include = ["eviscale*", "skill_builders*"]' in pyproject


def test_public_docs_use_one_unversioned_framework_name():
    public_files = [
        ROOT / "README.md",
        ROOT / "AGENTS.md",
        ROOT / "docs" / "ARCHITECTURE.md",
        ROOT / "docs" / "BASELINE.md",
        ROOT / "docs" / "EXPERIMENT_GUIDE.md",
        ROOT / "docs" / "REPOSITORY_LAYOUT.md",
        ROOT / "experiments" / "README.md",
    ]
    text = "\n".join(path.read_text(encoding="utf-8") for path in public_files)
    assert "EviScale" in text
    assert "AHA Core v6.0" not in text
    assert "EviScale v6.0" not in text
