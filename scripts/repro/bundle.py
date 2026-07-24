from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import yaml


BUNDLE_SCHEMA = "pcb-aha.repro-bundle.v1"
BUNDLE_DIRECTORY = "task2_704cc11"
SOURCE_COMMIT = "704cc114bfcb0b642290a0dc97f8dae9b00763f6"
ARCHIVE_NAME = "pcb-aha-704cc11-repro.tar.gz"
RELEASE_TAG = "aha-core-v6.0.0-repro-704cc11"
RELEASE_BASE_URL = (
    "https://github.com/Jasper-Liang12138/PCB-AHA/releases/download/"
    f"{RELEASE_TAG}"
)
RELEASE_MANIFEST = "configs/repro/task2_704cc11_release.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"{path}:{line_number} must contain a JSON object")
            rows.append(payload)
    return rows


def _sample_id(row: Mapping[str, Any]) -> str:
    return str(row.get("sample_id") or row.get("Id") or "").strip()


def _split(row: Mapping[str, Any]) -> str:
    return str(row.get("split") or "").strip()


def select_run_rows(
    rows: Sequence[Mapping[str, Any]],
    run_config: Mapping[str, Any],
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    train = [row for row in rows if _split(row) == "train"]
    train_limit = int(run_config.get("train_limit", 0))
    if train_limit:
        train = train[:train_limit]
    eval_splits = {str(value) for value in run_config.get("eval_splits") or ["val"]}
    evaluation = [row for row in rows if _split(row) in eval_splits]
    eval_limit = int(run_config.get("eval_limit", 0))
    if eval_limit:
        evaluation = evaluation[:eval_limit]
    selected_ids = [_sample_id(row) for row in train + evaluation]
    if any(not sample_id for sample_id in selected_ids):
        raise ValueError("selected manifest rows must have sample IDs")
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError("selected manifest rows contain duplicate sample IDs")
    return train, evaluation


def _media_uris(media_assets: Any) -> Iterable[str]:
    for asset in media_assets or ():
        if not isinstance(asset, Mapping):
            continue
        uri = str(asset.get("uri") or "").strip()
        if uri:
            yield uri


def row_asset_uris(row: Mapping[str, Any]) -> tuple[str, ...]:
    values = []
    image_path = str(row.get("image_path") or row.get("ImagePath") or "").strip()
    if image_path:
        values.append(image_path)
    values.extend(_media_uris(row.get("media_assets")))
    options = row.get("options") or row.get("Options") or ()
    option_rows = options.values() if isinstance(options, Mapping) else options
    for option in option_rows:
        if isinstance(option, Mapping):
            values.extend(_media_uris(option.get("media_assets")))
    return tuple(values)


def _safe_relative_asset(uri: str) -> Path:
    if "://" in uri:
        raise ValueError(f"remote media URI cannot enter a portable bundle: {uri}")
    normalized = uri.replace("\\", "/")
    pure_path = PurePosixPath(normalized)
    if pure_path.is_absolute() or ".." in pure_path.parts:
        raise ValueError(f"media URI must be a safe relative path: {uri}")
    parts = tuple(part for part in pure_path.parts if part not in {"", "."})
    if not parts:
        raise ValueError("media URI cannot be empty")
    return Path(*parts)


def _resolve_config_path(repo_root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else repo_root / path


def _copy_assets(
    rows: Sequence[Mapping[str, Any]],
    *,
    image_root: Path,
    destination: Path,
) -> tuple[list[str], int]:
    uris = sorted({uri for row in rows for uri in row_asset_uris(row)})
    root = image_root.resolve()
    total_bytes = 0
    copied = []
    for uri in uris:
        relative_path = _safe_relative_asset(uri)
        source = (root / relative_path).resolve()
        try:
            source.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"media path escapes image root: {uri}") from exc
        if not source.is_file():
            raise FileNotFoundError(f"manifest media is missing: {source}")
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(relative_path.as_posix())
        total_bytes += target.stat().st_size
    return copied, total_bytes


def _dependency_lock() -> str:
    packages = ("requests", "PyYAML", "stanza", "Pillow", "torch")
    rows = []
    for package in packages:
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
        rows.append(f"{package}=={version}")
    return "\n".join(rows) + "\n"


def _git_commit(repo_root: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ).stdout.strip()


def _sample_digest(rows: Sequence[Mapping[str, Any]]) -> str:
    payload = "\n".join(_sample_id(row) for row in rows) + "\n"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _write_checksums(bundle_root: Path) -> None:
    rows = []
    for path in sorted(bundle_root.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            rows.append(f"{sha256_file(path)}  {path.relative_to(bundle_root).as_posix()}")
    (bundle_root / "SHA256SUMS").write_text(
        "\n".join(rows) + "\n",
        encoding="utf-8",
    )


def _add_to_archive(archive: tarfile.TarFile, path: Path, arcname: str) -> None:
    info = archive.gettarinfo(str(path), arcname)
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = 0
    if info.isdir():
        info.mode = 0o755
        archive.addfile(info)
        return
    info.mode = 0o644
    with path.open("rb") as stream:
        archive.addfile(info, stream)


def _create_deterministic_archive(bundle_root: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as raw_stream:
        with gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=raw_stream,
            mtime=0,
        ) as gzip_stream:
            with tarfile.open(
                fileobj=gzip_stream,
                mode="w",
                format=tarfile.PAX_FORMAT,
            ) as archive:
                paths = [bundle_root, *sorted(bundle_root.rglob("*"))]
                for path in paths:
                    relative = path.relative_to(bundle_root.parent).as_posix()
                    _add_to_archive(archive, path, relative)


def build_bundle(
    *,
    repo_root: Path,
    config_path: Path,
    output: Path,
    dataset_license: Path,
    acknowledge_data_rights: bool,
) -> dict[str, Any]:
    if not acknowledge_data_rights:
        raise ValueError(
            "publishing data requires --acknowledge-data-rights and a dataset license"
        )
    if not dataset_license.is_file():
        raise FileNotFoundError(f"dataset license is missing: {dataset_license}")
    config_bytes = config_path.read_bytes()
    config = yaml.safe_load(config_bytes)
    if not isinstance(config, dict):
        raise ValueError("experiment config must contain a YAML object")
    paths = config.get("paths")
    if not isinstance(paths, Mapping):
        raise ValueError("experiment config must contain paths")
    manifest = _resolve_config_path(repo_root, str(paths["manifest"]))
    skill_bank = _resolve_config_path(repo_root, str(paths["skill_bank"]))
    signature_cache = _resolve_config_path(repo_root, str(paths["signature_cache"]))
    image_root = _resolve_config_path(repo_root, str(paths["image_root"]))
    for required in (manifest, skill_bank, signature_cache):
        if not required.is_file():
            raise FileNotFoundError(f"required reproduction input is missing: {required}")
    if not image_root.is_dir():
        raise FileNotFoundError(f"image root is missing: {image_root}")

    rows = _read_jsonl(manifest)
    train, evaluation = select_run_rows(rows, config.get("run") or {})
    selected_rows = train + evaluation
    selected_ids = {_sample_id(row) for row in selected_rows}
    cache_rows = _read_jsonl(signature_cache)
    cached_ids = {_sample_id(row) for row in cache_rows}
    missing_cache = sorted(selected_ids - cached_ids)
    if missing_cache:
        raise ValueError(
            "representation cache is incomplete for selected samples: "
            + ", ".join(missing_cache[:10])
        )

    with tempfile.TemporaryDirectory(prefix="pcb-aha-repro-") as directory:
        staging_root = Path(directory) / BUNDLE_DIRECTORY
        manifest_target = staging_root / "manifest" / manifest.name
        skill_target = staging_root / "skill_bank" / skill_bank.name
        cache_target = staging_root / "cache" / signature_cache.name
        for target in (manifest_target, skill_target, cache_target):
            target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest, manifest_target)
        shutil.copy2(skill_bank, skill_target)
        shutil.copy2(signature_cache, cache_target)
        copied_assets, asset_bytes = _copy_assets(
            selected_rows,
            image_root=image_root,
            destination=staging_root / "images",
        )
        shutil.copy2(dataset_license, staging_root / "LICENSE_DATASET")
        (staging_root / "requirements.lock").write_text(
            _dependency_lock(),
            encoding="utf-8",
        )
        metadata = {
            "schema_version": BUNDLE_SCHEMA,
            "source_method_commit": SOURCE_COMMIT,
            "packaging_commit": _git_commit(repo_root),
            "model": str(config.get("model") or ""),
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "inputs": {
                "manifest": {
                    "path": f"manifest/{manifest.name}",
                    "sha256": sha256_file(manifest),
                },
                "skill_bank": {
                    "path": f"skill_bank/{skill_bank.name}",
                    "sha256": sha256_file(skill_bank),
                },
                "signature_cache": {
                    "path": f"cache/{signature_cache.name}",
                    "sha256": sha256_file(signature_cache),
                },
                "image_root": "images",
            },
            "selection": {
                "train_limit": int((config.get("run") or {}).get("train_limit", 0)),
                "eval_limit": int((config.get("run") or {}).get("eval_limit", 0)),
                "eval_splits": list(
                    (config.get("run") or {}).get("eval_splits") or ["val"]
                ),
                "train_count": len(train),
                "evaluation_count": len(evaluation),
                "sample_count": len(selected_rows),
                "sample_id_sha256": _sample_digest(selected_rows),
                "asset_count": len(copied_assets),
                "asset_bytes": asset_bytes,
            },
            "sampling": config.get("sampling") or {},
            "token_budgets": config.get("token_budgets") or {},
            "input_budgets": config.get("input_budgets") or {},
            "concurrency": config.get("concurrency") or {},
            "dataset_license_file": "LICENSE_DATASET",
        }
        (staging_root / "bundle.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        _write_checksums(staging_root)
        verify_bundle(staging_root)
        _create_deterministic_archive(staging_root, output)

    archive_sha256 = sha256_file(output)
    checksum_path = output.with_suffix(output.suffix + ".sha256")
    checksum_path.write_text(
        f"{archive_sha256}  {output.name}\n",
        encoding="utf-8",
    )
    return {
        "archive": str(output),
        "archive_sha256": archive_sha256,
        "checksum": str(checksum_path),
        **metadata["selection"],
    }


def _checksum_rows(bundle_root: Path) -> list[tuple[str, Path]]:
    checksum_path = bundle_root / "SHA256SUMS"
    if not checksum_path.is_file():
        raise FileNotFoundError(f"bundle checksum manifest is missing: {checksum_path}")
    rows = []
    for line_number, line in enumerate(
        checksum_path.read_text(encoding="utf-8").splitlines(),
        1,
    ):
        if not line.strip():
            continue
        try:
            expected, relative = line.split("  ", 1)
        except ValueError as exc:
            raise ValueError(
                f"invalid SHA256SUMS line {line_number}: {line}"
            ) from exc
        relative_path = _safe_relative_asset(relative)
        rows.append((expected, bundle_root / relative_path))
    return rows


def verify_bundle(bundle_root: Path) -> dict[str, Any]:
    metadata_path = bundle_root / "bundle.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"bundle metadata is missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != BUNDLE_SCHEMA:
        raise ValueError("unsupported reproduction bundle schema")
    if metadata.get("source_method_commit") != SOURCE_COMMIT:
        raise ValueError("reproduction bundle targets a different method commit")
    for expected, path in _checksum_rows(bundle_root):
        if not path.is_file():
            raise FileNotFoundError(f"bundle file is missing: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"bundle checksum mismatch: {path}")
    inputs = metadata.get("inputs") or {}
    for key in ("manifest", "skill_bank", "signature_cache"):
        item = inputs.get(key)
        if not isinstance(item, Mapping):
            raise ValueError(f"bundle metadata is missing input: {key}")
        path = bundle_root / _safe_relative_asset(str(item.get("path") or ""))
        if sha256_file(path) != str(item.get("sha256") or ""):
            raise ValueError(f"original input checksum mismatch: {key}")
    manifest_path = bundle_root / _safe_relative_asset(inputs["manifest"]["path"])
    rows = _read_jsonl(manifest_path)
    selected_train, selected_eval = select_run_rows(
        rows,
        {
            "train_limit": int(metadata["selection"]["train_limit"]),
            "eval_limit": int(metadata["selection"]["eval_limit"]),
            "eval_splits": list(metadata["selection"]["eval_splits"]),
        },
    )
    selected = selected_train + selected_eval
    if _sample_digest(selected) != metadata["selection"]["sample_id_sha256"]:
        raise ValueError("bundle sample selection digest mismatch")
    image_root = bundle_root / str(inputs.get("image_root") or "images")
    for uri in sorted({uri for row in selected for uri in row_asset_uris(row)}):
        relative_path = _safe_relative_asset(uri)
        if not (image_root / relative_path).is_file():
            raise FileNotFoundError(f"bundle media is missing: {uri}")
    return metadata


def _safe_extract(archive_path: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    destination_root = destination.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        top_levels = {PurePosixPath(member.name).parts[0] for member in members}
        if top_levels != {BUNDLE_DIRECTORY}:
            raise ValueError("archive must contain exactly one reproduction bundle")
        for member in members:
            relative_path = _safe_relative_asset(member.name)
            target = (destination_root / relative_path).resolve()
            try:
                target.relative_to(destination_root)
            except ValueError as exc:
                raise ValueError("archive member escapes destination") from exc
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError("archive links and device files are forbidden")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise ValueError(f"unsupported archive member: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"cannot read archive member: {member.name}")
            with source, target.open("wb") as stream:
                shutil.copyfileobj(source, stream)
    return destination / BUNDLE_DIRECTORY


def install_archive(
    *,
    archive_path: Path,
    destination: Path,
    expected_sha256: str,
) -> dict[str, Any]:
    actual_sha256 = sha256_file(archive_path)
    if actual_sha256 != expected_sha256:
        raise ValueError("downloaded archive checksum mismatch")
    final_root = destination / BUNDLE_DIRECTORY
    if final_root.exists():
        return verify_bundle(final_root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="pcb-aha-install-",
        dir=destination.parent,
    ) as directory:
        temporary_destination = Path(directory)
        temporary_root = _safe_extract(archive_path, temporary_destination)
        metadata = verify_bundle(temporary_root)
        destination.mkdir(parents=True, exist_ok=True)
        temporary_root.replace(final_root)
    return metadata


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "PCB-AHA-Reproduction/1.0"},
    )
    with urllib.request.urlopen(request) as response, temporary.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    temporary.replace(destination)


def _read_archive_checksum(path: Path, archive_name: str) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split(None, 1)
        if name.strip().lstrip("*") == archive_name:
            return expected
    raise ValueError(f"checksum file does not contain {archive_name}")


def download_release(
    *,
    destination: Path,
    release_base_url: str = RELEASE_BASE_URL,
    cache_directory: Path,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    installed = destination / BUNDLE_DIRECTORY
    if installed.exists():
        return verify_bundle(installed)
    archive_path = cache_directory / ARCHIVE_NAME
    checksum_path = cache_directory / f"{ARCHIVE_NAME}.sha256"
    _download(f"{release_base_url.rstrip('/')}/{ARCHIVE_NAME}.sha256", checksum_path)
    release_checksum = _read_archive_checksum(checksum_path, ARCHIVE_NAME)
    expected = expected_sha256 or release_checksum
    if expected != release_checksum:
        raise ValueError("Git-pinned checksum disagrees with the release checksum")
    if not archive_path.is_file() or sha256_file(archive_path) != expected:
        _download(f"{release_base_url.rstrip('/')}/{ARCHIVE_NAME}", archive_path)
    return install_archive(
        archive_path=archive_path,
        destination=destination,
        expected_sha256=expected,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build, verify, install, or download a PCB-AHA reproduction bundle."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build")
    build.add_argument("--repo-root", type=Path, required=True)
    build.add_argument("--config", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--dataset-license", type=Path, required=True)
    build.add_argument("--acknowledge-data-rights", action="store_true")

    verify = subparsers.add_parser("verify")
    verify.add_argument("--bundle-root", type=Path, required=True)

    install = subparsers.add_parser("install")
    install.add_argument("--archive", type=Path, required=True)
    install.add_argument("--destination", type=Path, required=True)
    install.add_argument("--sha256", required=True)

    download = subparsers.add_parser("download")
    download.add_argument("--destination", type=Path, required=True)
    download.add_argument("--cache-directory", type=Path, required=True)
    download.add_argument(
        "--release-base-url",
        default=os.environ.get("PCB_AHA_REPRO_RELEASE_URL", RELEASE_BASE_URL),
    )
    download.add_argument("--expected-sha256")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "build":
        result = build_bundle(
            repo_root=args.repo_root.resolve(),
            config_path=args.config.resolve(),
            output=args.output.resolve(),
            dataset_license=args.dataset_license.resolve(),
            acknowledge_data_rights=args.acknowledge_data_rights,
        )
    elif args.command == "verify":
        result = verify_bundle(args.bundle_root.resolve())
    elif args.command == "install":
        result = install_archive(
            archive_path=args.archive.resolve(),
            destination=args.destination.resolve(),
            expected_sha256=args.sha256,
        )
    else:
        result = download_release(
            destination=args.destination.resolve(),
            release_base_url=args.release_base_url,
            cache_directory=args.cache_directory.resolve(),
            expected_sha256=args.expected_sha256,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
