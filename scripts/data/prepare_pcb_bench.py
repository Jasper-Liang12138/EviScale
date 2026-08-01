#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA_ROOT = REPOSITORY_ROOT / "data"
OPTION_PATTERN = re.compile(r"^\s*([A-Z])[.)]\s*(.*?)\s*$")
HEX_DIGEST_PATTERN = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Selection:
    sample_id: str
    split: str
    source_id: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path.name}")
    return payload


def read_selection(path: Path, expected_count: int = 100) -> list[Selection]:
    output: list[Selection] = []
    sample_ids: set[str] = set()
    source_ids: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        columns = line.split("\t")
        if len(columns) != 3:
            raise ValueError(f"invalid selection row: line {line_number}")
        selection = Selection(*(value.strip() for value in columns))
        if not selection.sample_id or selection.sample_id in sample_ids:
            raise ValueError(f"duplicate selection sample ID: line {line_number}")
        if selection.source_id in source_ids:
            raise ValueError(f"duplicate selection source ID: {selection.source_id}")
        if selection.split not in {"train", "val", "test"}:
            raise ValueError(f"invalid selection split: {selection.sample_id}")
        if not re.fullmatch(r"[a-z][a-z0-9_-]*:[^:\s]+", selection.source_id):
            raise ValueError(f"invalid selection source ID: {selection.sample_id}")
        sample_ids.add(selection.sample_id)
        source_ids.add(selection.source_id)
        output.append(selection)
    if len(output) != expected_count:
        raise ValueError(
            f"selection count mismatch: expected {expected_count}, got {len(output)}"
        )
    return output


def load_source_records(path: Path, source_key: str) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"invalid source record: {source_key} line {line_number}")
        upstream_id = str(row.get("Id") or "").strip()
        source_id = f"{source_key}:{upstream_id}"
        if not upstream_id or source_id in output:
            raise ValueError(f"duplicate source record: {source_id}")
        output[source_id] = row
    return output


def parse_question(value: str) -> tuple[str, list[list[str]]]:
    stem: list[str] = []
    options: list[list[str]] = []
    for line in str(value).splitlines():
        match = OPTION_PATTERN.match(line)
        if match:
            if match.group(1) in "ABCDE":
                options.append([match.group(1), match.group(2)])
        else:
            stem.append(line)
    question = "\n".join(stem).strip().rstrip(":").strip()
    expected_labels = [chr(ord("A") + index) for index in range(len(options))]
    labels = [row[0] for row in options]
    if not question or len(options) not in {4, 5} or labels != expected_labels:
        raise ValueError("malformed question options")
    if any(not row[1] for row in options):
        raise ValueError("malformed question options")
    return question, options


def _source_contract(source_id: str, source_path: str) -> tuple[str, str, str, str]:
    source_key = source_id.split(":", 1)[0]
    if source_key == "component":
        return (
            "Image-Text-Common-Basic-Component-Recognition_334_multiple_choice",
            "layout",
            "unknown",
            source_path,
        )
    if source_key == "routing":
        return (
            "Image-Text_CQ_Routing_Easy_Trace-Type-Identification_11",
            "routing",
            "easy",
            source_path,
        )
    raise ValueError(f"unknown source namespace: {source_id}")


def convert_record(
    selection: Selection,
    record: Mapping[str, Any],
    task_root: Path,
    *,
    source_path: str,
    upstream_commit: str,
) -> dict[str, Any]:
    try:
        question, options = parse_question(str(record["Question"]))
    except (KeyError, ValueError) as error:
        raise ValueError(f"malformed question: {selection.source_id}") from error
    answer = str(record.get("Answer") or "").strip().upper()
    if answer not in {row[0] for row in options}:
        raise ValueError(f"invalid gold answer: {selection.source_id}")
    image_uri = str(record.get("ImagePath") or "").strip()
    image_path = (task_root / image_uri).resolve()
    try:
        image_path.relative_to(task_root.resolve())
    except ValueError as error:
        raise ValueError(f"image path escapes task root: {selection.source_id}") from error
    if not image_path.is_file():
        raise ValueError(f"missing image: {selection.source_id}")
    topic, domain, difficulty, relative_source = _source_contract(
        selection.source_id, source_path
    )
    return {
        "sample_id": selection.sample_id,
        "task": "task2",
        "modality": "image-text",
        "question_type": "choice",
        "group_id": f"task2:image:{image_uri}",
        "topic": topic,
        "domain": domain,
        "difficulty": difficulty,
        "question": question,
        "answer": answer,
        "image_path": image_uri,
        "source_path": relative_source,
        "source_link": None,
        "license": None,
        "options": options,
        "split": selection.split,
        "metadata": {
            "pcb_bench_source_id": selection.source_id,
            "pcb_bench_commit": upstream_commit,
        },
    }


def _git_commit(source_root: Path) -> str | None:
    if not (source_root / ".git").exists():
        return None
    completed = subprocess.run(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def _digest_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _manifest_text(rows: list[dict[str, Any]]) -> str:
    return "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in rows
    )


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        stream.write(content)
        temporary_path = Path(stream.name)
    temporary_path.replace(path)


def prepare_dataset(
    source_root: Path,
    output_dir: Path,
    metadata_root: Path = DEFAULT_METADATA_ROOT,
) -> dict[str, Any]:
    source_root = source_root.resolve()
    metadata_root = metadata_root.resolve()
    source_spec = _read_object(metadata_root / "pcb_bench_source.json")
    checksums = _read_object(metadata_root / "checksums.json")
    expected_count = int(checksums.get("expected_samples") or 100)
    selection_path = metadata_root / "formal_selection.tsv"
    expected_selection_hash = str(checksums.get("selection_sha256") or "")
    if sha256_file(selection_path) != expected_selection_hash:
        raise ValueError("selection checksum mismatch")
    selections = read_selection(selection_path, expected_count)

    expected_commit = str(source_spec.get("commit") or "")
    actual_commit = _git_commit(source_root)
    if actual_commit is not None and actual_commit != expected_commit:
        raise ValueError("PCB-Bench checkout commit mismatch")
    task_root = source_root / str(source_spec.get("task_root") or "")
    source_paths = source_spec.get("sources")
    source_hashes = checksums.get("source_files")
    if not isinstance(source_paths, Mapping) or not isinstance(source_hashes, Mapping):
        raise ValueError("invalid source metadata")

    source_records: dict[str, dict[str, Any]] = {}
    resolved_sources: dict[str, Path] = {}
    for source_key, relative_path_value in source_paths.items():
        relative_path = str(relative_path_value)
        path = task_root / relative_path
        if sha256_file(path) != str(source_hashes.get(source_key) or ""):
            raise ValueError(f"source checksum mismatch: {source_key}")
        resolved_sources[str(source_key)] = path
        for source_id, row in load_source_records(path, str(source_key)).items():
            if source_id in source_records:
                raise ValueError(f"duplicate source record: {source_id}")
            source_records[source_id] = row

    rows: list[dict[str, Any]] = []
    for selection in selections:
        record = source_records.get(selection.source_id)
        if record is None:
            raise ValueError(f"unknown selected source ID: {selection.source_id}")
        source_key = selection.source_id.split(":", 1)[0]
        rows.append(convert_record(
            selection,
            record,
            task_root,
            source_path=(
                f"{source_spec['task_root']}/{source_spec['sources'][source_key]}"
            ),
            upstream_commit=expected_commit,
        ))

    evaluation_rows = [row for row in rows if row["split"] in {"val", "test"}]
    expected_eval_count = int(checksums.get("expected_eval_samples") or 100)
    if len(evaluation_rows) != expected_eval_count:
        raise ValueError(
            f"evaluation count mismatch: expected {expected_eval_count}, "
            f"got {len(evaluation_rows)}"
        )
    formal_text = _manifest_text(rows)
    eval_text = _manifest_text(evaluation_rows)
    formal_sample_ids_hash = _digest_text(
        "\n".join(row["sample_id"] for row in rows)
    )
    eval_sample_ids_hash = _digest_text(
        "\n".join(row["sample_id"] for row in evaluation_rows)
    )
    formal_manifest_hash = _digest_text(formal_text)
    eval_manifest_hash = _digest_text(eval_text)
    expected_digests = {
        "formal sample ID": (formal_sample_ids_hash, checksums.get("formal_sample_ids_sha256")),
        "Eval100 sample ID": (eval_sample_ids_hash, checksums.get("eval_sample_ids_sha256")),
        "formal manifest": (formal_manifest_hash, checksums.get("formal_manifest_sha256")),
        "Eval100 manifest": (eval_manifest_hash, checksums.get("eval_manifest_sha256")),
    }
    for label, (actual, expected) in expected_digests.items():
        if expected and actual != expected:
            raise ValueError(f"{label} digest mismatch")

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(output_dir / "task2_formal_270.jsonl", formal_text)
    _atomic_write(output_dir / "task2_eval100.jsonl", eval_text)

    report = {
        "schema_version": 1,
        "sample_count": len(evaluation_rows),
        "formal_sample_count": len(rows),
        "source_repository": str(source_spec.get("repository") or ""),
        "source_commit": expected_commit,
        "checkout_commit_verified": actual_commit is not None,
        "source_file_sha256": {
            key: sha256_file(path) for key, path in sorted(resolved_sources.items())
        },
        "selection_sha256": sha256_file(selection_path),
        "formal_sample_ids_sha256": formal_sample_ids_hash,
        "eval_sample_ids_sha256": eval_sample_ids_hash,
        "formal_manifest_sha256": formal_manifest_hash,
        "eval_manifest_sha256": eval_manifest_hash,
    }
    report_path = output_dir / "build.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare the frozen EviScale Eval100 manifest from PCB-Bench."
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--metadata-root", type=Path, default=DEFAULT_METADATA_ROOT)
    args = parser.parse_args(argv)
    report = prepare_dataset(args.source, args.output_dir, args.metadata_root)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
