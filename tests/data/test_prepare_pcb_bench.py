import hashlib
import json
from pathlib import Path

import pytest

from eviscale.adapters.task2.codec import Task2DatasetCodec
from scripts.data.prepare_pcb_bench import (
    parse_question,
    prepare_dataset,
    read_selection,
)


SOURCE_PATHS = {
    "component": "data/processed/component.jsonl",
    "routing": "data/processed/routing.jsonl",
}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path: Path, *, missing_image: bool = False):
    source_root = tmp_path / "PCB-Bench"
    task_root = source_root / "Task2"
    train_image = task_root / "data/images/train.png"
    component_image = task_root / "data/images/component.png"
    routing_image = task_root / "data/images/routing.png"
    if not missing_image:
        train_image.parent.mkdir(parents=True, exist_ok=True)
        train_image.write_bytes(b"train")
        component_image.write_bytes(b"component")
        routing_image.write_bytes(b"routing")
    component_path = task_root / SOURCE_PATHS["component"]
    routing_path = task_root / SOURCE_PATHS["routing"]
    _write_jsonl(component_path, [
        {
            "Id": 1,
            "Question": "Training question?\nA. One\nB. Two\nC. Three\nD. Four\nE. None",
            "Answer": "A",
            "ImagePath": "data/images/train.png",
        },
        {
            "Id": 2,
            "Question": "Which package is shown?:\nA. DIP\nB. SOT-23\nC. QFN\nD. BGA\nE. Both B and C\nF. None",
            "Answer": "B",
            "ImagePath": "data/images/component.png",
        },
    ])
    _write_jsonl(routing_path, [{
        "Id": 1,
        "Question": "Which route is incorrect?\n A. Left\n B. Right\n C. Both\n D. Neither",
        "Answer": "A",
        "ImagePath": "data/images/routing.png",
    }])

    metadata = tmp_path / "metadata"
    metadata.mkdir()
    (metadata / "pcb_bench_source.json").write_text(json.dumps({
        "repository": "https://github.com/digailab/PCB-Bench.git",
        "commit": "fixture",
        "task_root": "Task2",
        "sources": SOURCE_PATHS,
    }), encoding="utf-8")
    (metadata / "formal_selection.tsv").write_text(
        "sample-train\ttrain\tcomponent:1\n"
        "sample-component\tval\tcomponent:2\n"
        "sample-routing\ttest\trouting:1\n",
        encoding="utf-8",
    )
    checksums = {
        "expected_samples": 3,
        "expected_eval_samples": 2,
        "source_files": {
            "component": _sha256(component_path),
            "routing": _sha256(routing_path),
        },
        "selection_sha256": _sha256(metadata / "formal_selection.tsv"),
    }
    (metadata / "checksums.json").write_text(
        json.dumps(checksums), encoding="utf-8"
    )
    return source_root, metadata


def test_prepares_namespaced_records_in_frozen_order(tmp_path: Path):
    source_root, metadata = _fixture(tmp_path)
    output = tmp_path / "output"

    report = prepare_dataset(source_root, output, metadata)

    rows = [
        json.loads(line)
        for line in (output / "task2_eval100.jsonl").read_text().splitlines()
    ]
    assert [row["sample_id"] for row in rows] == [
        "sample-component", "sample-routing"
    ]
    assert rows[0]["question"] == "Which package is shown?"
    assert rows[0]["options"][1] == ["B", "SOT-23"]
    assert len(rows[0]["options"]) == 5
    assert rows[0]["answer"] == "B"
    assert rows[0]["image_path"] == "data/images/component.png"
    assert rows[0]["metadata"]["pcb_bench_source_id"] == "component:2"
    assert report["sample_count"] == 2
    assert report["formal_sample_count"] == 3


def test_output_loads_with_existing_task2_codec(tmp_path: Path):
    source_root, metadata = _fixture(tmp_path)
    output = tmp_path / "output"
    prepare_dataset(source_root, output, metadata)

    problems = Task2DatasetCodec().load(output / "task2_eval100.jsonl")

    assert len(problems) == 2
    assert problems[0].gold_answer.answer_id == "B"
    assert problems[1].split == "test"


def test_rejects_source_checksum_mismatch(tmp_path: Path):
    source_root, metadata = _fixture(tmp_path)
    checksums = json.loads((metadata / "checksums.json").read_text())
    checksums["source_files"]["component"] = "0" * 64
    (metadata / "checksums.json").write_text(json.dumps(checksums))

    with pytest.raises(ValueError, match="source checksum mismatch: component"):
        prepare_dataset(source_root, tmp_path / "output", metadata)


def test_rejects_missing_image(tmp_path: Path):
    source_root, metadata = _fixture(tmp_path, missing_image=True)

    with pytest.raises(ValueError, match="missing image: component:1"):
        prepare_dataset(source_root, tmp_path / "output", metadata)


def test_build_report_contains_no_dataset_text(tmp_path: Path):
    source_root, metadata = _fixture(tmp_path)
    output = tmp_path / "output"
    prepare_dataset(source_root, output, metadata)

    report_text = (output / "build.json").read_text()

    assert "Which package is shown" not in report_text
    assert "SOT-23" not in report_text


def test_public_metadata_is_portable_and_does_not_track_upstream_content():
    root = Path(__file__).resolve().parents[2]
    source = json.loads((root / "data/pcb_bench_source.json").read_text())
    assert source["repository"] == "https://github.com/digailab/PCB-Bench.git"
    assert source["commit"] == "7a4e48505c3f80b107dd798ee9ff71898886f4a9"
    metadata_text = "".join(
        path.read_text(encoding="utf-8")
        for path in (root / "data").glob("*.json")
    )
    assert "/work/home" not in metadata_text
    assert "/Users/" not in metadata_text
    assert not list((root / "data").rglob("*.png"))
    assert not list((root / "data").rglob("*.jsonl"))


def test_rejects_duplicate_source_selection(tmp_path: Path):
    selection = tmp_path / "selection.tsv"
    selection.write_text(
        "sample-a\tval\tcomponent:1\n"
        "sample-b\ttest\tcomponent:1\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate selection source ID"):
        read_selection(selection, expected_count=2)


def test_rejects_non_contiguous_option_labels():
    with pytest.raises(ValueError, match="malformed question options"):
        parse_question("Question?\nA. One\nC. Three\nD. Four\nE. Five")


def test_rejects_image_path_traversal(tmp_path: Path):
    source_root, metadata = _fixture(tmp_path)
    source_spec = json.loads((metadata / "pcb_bench_source.json").read_text())
    component_path = source_root / source_spec["task_root"] / SOURCE_PATHS["component"]
    rows = [json.loads(line) for line in component_path.read_text().splitlines()]
    rows[1]["ImagePath"] = "../../outside.png"
    _write_jsonl(component_path, rows)
    checksums = json.loads((metadata / "checksums.json").read_text())
    checksums["source_files"]["component"] = _sha256(component_path)
    (metadata / "checksums.json").write_text(json.dumps(checksums))

    with pytest.raises(ValueError, match="image path escapes task root: component:2"):
        prepare_dataset(source_root, tmp_path / "output", metadata)


def test_source_row_order_does_not_change_selected_output(tmp_path: Path):
    source_root, metadata = _fixture(tmp_path)
    first_output = tmp_path / "first"
    prepare_dataset(source_root, first_output, metadata)
    component_path = source_root / "Task2" / SOURCE_PATHS["component"]
    rows = [json.loads(line) for line in component_path.read_text().splitlines()]
    _write_jsonl(component_path, list(reversed(rows)))
    checksums = json.loads((metadata / "checksums.json").read_text())
    checksums["source_files"]["component"] = _sha256(component_path)
    (metadata / "checksums.json").write_text(json.dumps(checksums))

    second_output = tmp_path / "second"
    prepare_dataset(source_root, second_output, metadata)

    assert (first_output / "task2_formal_270.jsonl").read_bytes() == (
        second_output / "task2_formal_270.jsonl"
    ).read_bytes()
