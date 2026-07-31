#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path


ARCHIVE_ROOT = "EviScale_main_method_comparison"
EXCLUDED_NAMES = {
    ".git",
    ".pytest_cache",
    "__pycache__",
    "CITATION.cff",
    "outputs",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}
FIXED_TIMESTAMP = (2020, 1, 1, 0, 0, 0)


def _included_files(source: Path) -> list[Path]:
    files: list[Path] = []
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        if (
            not path.is_file()
            or any(part in EXCLUDED_NAMES for part in relative.parts)
            or path.suffix in EXCLUDED_SUFFIXES
        ):
            continue
        files.append(path)
    return sorted(files, key=lambda path: path.relative_to(source).as_posix())


def _anonymous_bytes(path: Path, source: Path) -> bytes:
    data = path.read_bytes()
    if path.relative_to(source).as_posix() == "LICENSE":
        data = data.replace(
            b"Copyright (c) 2026 EviScale Authors",
            b"Copyright (c) 2026 Anonymous Authors",
        )
    return data


def build_archive(source: Path, output: Path) -> str:
    source = source.resolve()
    output = output.resolve()
    if not source.is_dir():
        raise ValueError(f"source directory does not exist: {source}")
    if source == output or source in output.parents:
        raise ValueError("output archive must be outside the source directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with zipfile.ZipFile(
        temporary,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as archive:
        for path in _included_files(source):
            relative = path.relative_to(source).as_posix()
            info = zipfile.ZipInfo(
                filename=f"{ARCHIVE_ROOT}/{relative}",
                date_time=FIXED_TIMESTAMP,
            )
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            info.create_system = 3
            archive.writestr(info, _anonymous_bytes(path, source), compresslevel=9)
    temporary.replace(output)
    return hashlib.sha256(output.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a deterministic anonymous code-supplement archive."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    digest = build_archive(args.source, args.output)
    print(f"{args.output} sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
