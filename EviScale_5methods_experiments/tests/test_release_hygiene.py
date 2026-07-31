from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _release_text() -> str:
    suffixes = {".py", ".md", ".yaml", ".yml", ".json", ".cff", ".txt", ".example"}
    chunks = []
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and (path.suffix in suffixes or path.name in {"LICENSE"}):
            chunks.append(path.read_text(encoding="utf-8"))
    return "\n".join(chunks)


def test_required_release_documents_exist() -> None:
    required = {
        "README.md",
        "LICENSE",
        "CITATION.cff",
        "THIRD_PARTY_NOTICES.md",
        "requirements.txt",
        ".env.example",
        "docs/RUNNING_GUIDE.md",
        "docs/METHOD_DETAILS.md",
        "docs/REPRODUCIBILITY.md",
        "docs/RESULT_FORMAT.md",
        "docs/SOURCE_MANIFEST.json",
    }
    assert required.issubset(
        path.relative_to(ROOT).as_posix() for path in ROOT.rglob("*") if path.is_file()
    )


def test_running_guide_covers_the_complete_reproduction_workflow() -> None:
    guide = (ROOT / "docs" / "RUNNING_GUIDE.md").read_text(encoding="utf-8")
    required_sections = {
        "Prerequisites",
        "Installation",
        "API Configuration",
        "Dataset Preparation",
        "No-Cost Validation",
        "Run One Job",
        "Run the Complete Matrix",
        "Concurrency and Cost",
        "Resume an Interrupted Job",
        "Aggregate Results",
        "Output Layout",
        "Troubleshooting",
    }
    headings = {
        match.group(1).strip()
        for match in re.finditer(r"^#{2,3}\s+(.+)$", guide, flags=re.MULTILINE)
    }
    assert required_sections.issubset(headings)


def test_source_manifest_covers_all_methods_and_matches_release_hashes() -> None:
    manifest = json.loads(
        (ROOT / "docs" / "SOURCE_MANIFEST.json").read_text(encoding="utf-8")
    )
    rows = manifest["sources"]
    assert {row["method_id"] for row in rows} == {
        "graph_of_thoughts",
        "self_refine",
        "ranked_voting_sc",
        "debate_or_vote",
        "eviscale",
    }
    for row in rows:
        release_path = ROOT / row["release_path"]
        assert release_path.is_file()
        assert row["release_sha256"] == _sha256(release_path)
        assert re.fullmatch(r"[0-9a-f]{40}|not-versioned", row["source_commit"])
        assert re.fullmatch(r"[0-9a-f]{64}", row["source_sha256"])


def test_source_manifest_covers_supplement_without_changing_primary_matrix() -> None:
    manifest = json.loads(
        (ROOT / "docs" / "SOURCE_MANIFEST.json").read_text(encoding="utf-8")
    )
    rows = manifest["supplemental_sources"]
    assert len(rows) == 2
    assert {row["method_id"] for row in rows} == {"all_evidence_one_shot_ea"}
    for row in rows:
        release_path = ROOT / row["release_path"]
        assert release_path.is_file()
        assert row["release_sha256"] == _sha256(release_path)
        assert re.fullmatch(r"[0-9a-f]{40}", row["source_commit"])
        assert re.fullmatch(r"[0-9a-f]{64}", row["source_sha256"])


def test_release_text_contains_no_secrets_private_paths_or_legacy_public_name() -> None:
    text = _release_text()
    forbidden = {
        "OpenRouter key": r"sk-or-" + r"v1-[A-Za-z0-9_-]+",
        "server path": re.escape("/work" + "/home/"),
        "personal path": re.escape("/Users" + "/"),
        "private IPv4 endpoint": r"\b(?:10|127|192\.168)\.\d{1,3}\.\d{1,3}\.\d{1,3}\b",
        "legacy public method name": r"\b" + "PCB" + r"-AHA\b",
    }
    for label, pattern in forbidden.items():
        assert re.search(pattern, text) is None, label


def test_environment_example_contains_names_but_no_values() -> None:
    rows = [
        line.strip()
        for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert "OPENROUTER_API_KEY=" in rows
    assert all(not row.split("=", 1)[1] for row in rows)


def test_mit_license_and_third_party_notices_are_explicit() -> None:
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")

    assert "MIT License" in license_text
    assert "Permission is hereby granted" in license_text
    assert "Graph of Thoughts" in notices and "BSD-3-Clause" in notices
    assert "RankedVotingSC" in notices and "MIT" in notices


def test_anonymous_supplement_is_deterministic_and_identity_free(tmp_path: Path) -> None:
    first = tmp_path / "supplement-a.zip"
    second = tmp_path / "supplement-b.zip"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "build_anonymous_supplement.py"),
        "--source",
        str(ROOT),
    ]
    subprocess.run([*command, "--output", str(first)], check=True, capture_output=True)
    subprocess.run([*command, "--output", str(second)], check=True, capture_output=True)
    assert _sha256(first) == _sha256(second)

    with zipfile.ZipFile(first) as archive:
        names = set(archive.namelist())
        assert "EviScale_5methods_experiments/README.md" in names
        assert (
            "EviScale_5methods_experiments/eviscale_repro/runner.py" in names
        )
        assert "EviScale_5methods_experiments/CITATION.cff" not in names
        assert not any(
            part in {"outputs", "__pycache__", ".pytest_cache", ".git"}
            for name in names
            for part in Path(name).parts
        )
        text = "\n".join(
            archive.read(name).decode("utf-8", errors="ignore")
            for name in sorted(names)
            if not name.endswith("/")
        )

    forbidden = (
        "Keke" + "LI0",
        "kli" + "800",
        "@connect." + "hkust-gz.edu.cn",
        "github.com/" + "Jasper-Liang12138",
        "/work" + "/home/",
        "/Users" + "/",
    )
    assert all(value not in text for value in forbidden)
    assert re.search(r"sk-or-" + r"v1-[A-Za-z0-9_-]{20,}", text) is None
    assert "Copyright (c) 2026 Anonymous Authors" in text
