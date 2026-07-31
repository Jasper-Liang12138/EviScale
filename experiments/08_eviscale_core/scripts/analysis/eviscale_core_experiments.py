"""Shared utilities for the EviScale E02/E03/E06/E07 experiments."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import statistics
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import yaml


SOURCES = ("baseline", "raw", "skill")
REQUIRED_REGISTRY_FIELDS = {
    "run_id",
    "condition",
    "model_id",
    "candidate_seed",
    "verifier_seed",
    "trace_path",
    "manifest_path",
    "artifact_path",
    "sample_count",
    "trace_sha256",
    "config_sha256",
    "normalizer_version",
    "prompt_version",
    "tokenizer_revision",
}
STATUS_RANK = {"INVALID": 0, "NEI": 1, "PARTIAL": 2, "FULL": 3}
TOKEN_BAND_WIDTH = 64
BM25_K1 = 1.2
BM25_B = 0.75
_TERM_RE = re.compile(r"[a-z0-9]+")


def stable_digest(*parts: Any) -> str:
    encoded = "\0".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def digest_payload(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(payload)
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    os.replace(temporary, path)


def append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(row, ensure_ascii=False, default=str) + "\n").encode(
        "utf-8"
    )
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        view = memoryview(encoded)
        while view:
            view = view[os.write(descriptor, view) :]
    finally:
        os.close(descriptor)


def normalize_answer(value: Any) -> str | None:
    if isinstance(value, Mapping):
        value = (
            value.get("option_id")
            or value.get("answer_id")
            or value.get("answer")
        )
    answer = str(value or "").strip().upper()
    return answer or None


def hypothesis_answer(hypothesis: Mapping[str, Any]) -> str | None:
    if hypothesis.get("abstain"):
        return None
    return normalize_answer(hypothesis.get("locked_answer"))


def candidate_slots(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    sample_id = str(row.get("sample_id") or "")
    hypotheses = row.get("hypotheses") or {}
    result = []
    for source in SOURCES:
        answer = hypothesis_answer(hypotheses.get(source) or {})
        result.append(
            {
                "slot_id": source,
                "candidate_id": f"cand_{stable_digest(sample_id, source, answer)[:12]}",
                "answer": answer,
                "abstain": answer is None,
            }
        )
    return result


def candidate_set(row: Mapping[str, Any]) -> set[str]:
    return {
        str(slot["answer"])
        for slot in candidate_slots(row)
        if slot.get("answer")
    }


def trace_row_is_success(row: Mapping[str, Any]) -> bool:
    return bool(
        row.get("sample_id")
        and isinstance(row.get("hypotheses"), Mapping)
        and isinstance(row.get("adjudication"), Mapping)
        and normalize_answer((row.get("decision") or {}).get("final_answer"))
    )


def canonicalize_trace(
    trace_path: Path,
    *,
    expected_count: int,
    attempts_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = read_jsonl(trace_path)
    successful_attempts: dict[str, int] = {}
    if attempts_path and attempts_path.exists():
        for attempt in read_jsonl(attempts_path):
            if str(attempt.get("outcome") or "").upper() != "SUCCESS":
                continue
            sample_id = str(attempt.get("sample_id") or "")
            if sample_id:
                successful_attempts[sample_id] = max(
                    successful_attempts.get(sample_id, 0),
                    int(attempt.get("attempt_index") or 0),
                )

    by_sample: dict[str, tuple[int, dict[str, Any]]] = {}
    duplicate_counts: Counter[str] = Counter()
    rejected_rows = []
    for line_index, row in enumerate(rows, 1):
        sample_id = str(row.get("sample_id") or "")
        if not sample_id or not trace_row_is_success(row):
            rejected_rows.append(
                {
                    "line_index": line_index,
                    "sample_id": sample_id,
                    "reason": "not_a_complete_success_record",
                }
            )
            continue
        if sample_id in by_sample:
            duplicate_counts[sample_id] += 1
        by_sample[sample_id] = (line_index, row)

    canonical = [value[1] for _, value in sorted(by_sample.items())]
    if len(canonical) != expected_count:
        raise ValueError(
            f"{trace_path} has {len(canonical)} canonical successes; "
            f"expected {expected_count}"
        )
    manifest = []
    for sample_id, (line_index, row) in sorted(by_sample.items()):
        manifest.append(
            {
                "sample_id": sample_id,
                "trace_line_index": line_index,
                "success_attempt_index": successful_attempts.get(sample_id),
                "row_sha256": digest_payload(row),
                "candidate_ids": [
                    slot["candidate_id"]
                    for slot in candidate_slots(row)
                    if not slot["abstain"]
                ],
                "final_answer": normalize_answer(
                    (row.get("decision") or {}).get("final_answer")
                ),
                "gold_answer": normalize_answer(row.get("gold_answer")),
            }
        )
    diagnostics = {
        "trace_path": str(trace_path),
        "physical_row_count": len(rows),
        "canonical_success_count": len(canonical),
        "duplicate_sample_count": len(duplicate_counts),
        "duplicate_rows_removed": sum(duplicate_counts.values()),
        "duplicate_counts": dict(sorted(duplicate_counts.items())),
        "rejected_rows": rejected_rows,
        "selection_rule": "last_complete_success_record_per_sample",
    }
    return canonical, {"records": manifest, "diagnostics": diagnostics}


def load_registry(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("formal registry must be a YAML mapping")
    runs = payload.get("runs")
    if not isinstance(runs, list):
        raise ValueError("formal registry requires a runs list")
    seen = set()
    for index, run in enumerate(runs):
        if not isinstance(run, dict):
            raise ValueError(f"registry run {index} is not a mapping")
        missing = REQUIRED_REGISTRY_FIELDS - set(run)
        if missing:
            raise ValueError(f"registry run {index} missing {sorted(missing)}")
        key = (
            str(run["model_id"]),
            str(run["candidate_seed"]),
            str(run["verifier_seed"]),
            str(run["condition"]),
        )
        if key in seen:
            raise ValueError(f"duplicate canonical registry key: {key}")
        seen.add(key)
    return payload


def _manifest_sample_ids(path: Path) -> set[str]:
    sample_ids = set()
    for row in read_jsonl(path):
        sample_id = str(row.get("sample_id") or row.get("id") or "")
        if not sample_id:
            raise ValueError(f"manifest row has no sample_id: {path}")
        if sample_id in sample_ids:
            raise ValueError(f"manifest contains duplicate sample_id: {sample_id}")
        sample_ids.add(sample_id)
    return sample_ids


def validate_trace_manifest_alignment(
    trace_ids: set[str],
    manifest_ids: set[str],
    *,
    expected_count: int,
) -> None:
    if len(trace_ids) != expected_count:
        raise ValueError(
            f"trace must contain exactly {expected_count} unique sample IDs"
        )
    extra_trace = trace_ids - manifest_ids
    if extra_trace:
        raise ValueError(
            "trace contains samples outside manifest; "
            f"extra_trace={sorted(extra_trace)[:5]}"
        )


def _validate_canonical_row(row: Mapping[str, Any]) -> None:
    sample_id = str(row.get("sample_id") or "")
    if not normalize_answer(row.get("gold_answer")):
        raise ValueError(f"{sample_id} has no gold answer")
    if not candidate_set(row):
        raise ValueError(f"{sample_id} has no candidate slots")
    adjudication = row.get("adjudication") or {}
    semantic_spec = adjudication.get("semantic_spec") or {}
    clauses = semantic_spec.get("clauses") or adjudication.get("clauses")
    if not isinstance(clauses, Mapping) or not clauses:
        raise ValueError(f"{sample_id} has no cached Clauses")
    if not isinstance(adjudication.get("evidence_proposals"), list):
        raise ValueError(f"{sample_id} has no Evidence proposals")
    if not isinstance(adjudication.get("atomic_evidence"), list):
        raise ValueError(f"{sample_id} has no Atomic Evidence")


def _validate_evidence_sharing_dependency(
    dependency: Mapping[str, Any],
) -> dict[str, Any]:
    trace_path = Path(str(dependency["trace_path"]))
    config_path = Path(str(dependency["config_path"]))
    manifest_path = Path(str(dependency["manifest_path"]))
    if sha256_file(trace_path) != str(dependency["trace_sha256"]):
        raise ValueError("evidence-sharing trace SHA256 mismatch")
    if sha256_file(config_path) != str(dependency["config_sha256"]):
        raise ValueError("evidence-sharing config SHA256 mismatch")
    if sha256_file(manifest_path) != str(dependency["manifest_sha256"]):
        raise ValueError("evidence-sharing manifest SHA256 mismatch")
    rows = read_jsonl(trace_path)
    sample_ids = {str(row.get("sample_id") or "") for row in rows}
    if len(rows) != 100 or len(sample_ids) != 100:
        raise ValueError("evidence-sharing trace is not exactly 100 unique rows")
    validate_trace_manifest_alignment(
        sample_ids,
        _manifest_sample_ids(manifest_path),
        expected_count=100,
    )
    for row in rows:
        _validate_canonical_row(row)
    seed_reports = []
    for seed_run in dependency.get("seed_runs", []):
        frozen_config = Path(str(seed_run["frozen_config_path"]))
        if sha256_file(frozen_config) != str(seed_run["config_sha256"]):
            raise ValueError(
                f"seed {seed_run['verifier_seed']} config SHA256 mismatch"
            )
        local_rows = read_jsonl(Path(str(seed_run["local_records_path"])))
        shared_rows = read_jsonl(Path(str(seed_run["shared_records_path"])))
        local_ids = {str(row.get("sample_id") or "") for row in local_rows}
        shared_ids = {str(row.get("sample_id") or "") for row in shared_rows}
        if len(local_rows) != 100 or local_ids != sample_ids:
            raise ValueError(
                f"seed {seed_run['verifier_seed']} Local records are not 100/100"
            )
        if len(shared_rows) != 100 or shared_ids != sample_ids:
            raise ValueError(
                f"seed {seed_run['verifier_seed']} Shared records are not 100/100"
            )
        model_calls_path = Path(str(seed_run["model_calls_path"]))
        if not model_calls_path.exists() or not read_jsonl(model_calls_path):
            raise ValueError(
                f"seed {seed_run['verifier_seed']} has no model calls"
            )
        seed_reports.append(
            {
                "verifier_seed": seed_run["verifier_seed"],
                "local_record_count": len(local_rows),
                "shared_record_count": len(shared_rows),
            }
        )
    return {
        "run_id": dependency["run_id"],
        "status": "VALID",
        "sample_count": len(rows),
        "seed_runs": seed_reports,
    }


def validate_registry(
    registry: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    canonical_by_run: dict[str, list[dict[str, Any]]] = {}
    canonical_manifest = []
    run_reports = []
    errors = []
    for run in registry.get("runs", []):
        if not run.get("enabled", True):
            run_reports.append(
                {
                    "run_id": run["run_id"],
                    "status": "DISABLED",
                    "reason": run.get("disabled_reason"),
                }
            )
            continue
        run_id = str(run["run_id"])
        trace_path = Path(str(run["trace_path"]))
        artifact_path = Path(str(run["artifact_path"]))
        config_path = Path(str(run.get("config_path") or ""))
        manifest_path = Path(str(run["manifest_path"]))
        report = {"run_id": run_id, "status": "VALID"}
        try:
            if int(run["sample_count"]) != 100:
                raise ValueError("formal runs must declare sample_count=100")
            if sha256_file(trace_path) != str(run["trace_sha256"]):
                raise ValueError("trace SHA256 mismatch")
            if config_path.exists():
                actual_config_sha = sha256_file(config_path)
            else:
                actual_config_sha = digest_payload(run.get("config") or {})
            if actual_config_sha != str(run["config_sha256"]):
                raise ValueError("config SHA256 mismatch")
            if not manifest_path.exists():
                raise ValueError("manifest path does not exist")
            if run.get("manifest_sha256") and sha256_file(manifest_path) != str(
                run["manifest_sha256"]
            ):
                raise ValueError("manifest SHA256 mismatch")
            attempts_path = artifact_path / "attempts.jsonl"
            rows, manifest = canonicalize_trace(
                trace_path,
                expected_count=int(run["sample_count"]),
                attempts_path=attempts_path,
            )
            manifest_ids = _manifest_sample_ids(manifest_path)
            trace_ids = {str(row.get("sample_id") or "") for row in rows}
            validate_trace_manifest_alignment(
                trace_ids,
                manifest_ids,
                expected_count=int(run["sample_count"]),
            )
            for row in rows:
                _validate_canonical_row(row)
            canonical_by_run[run_id] = rows
            for item in manifest["records"]:
                canonical_manifest.append(
                    {
                        **item,
                        "run_id": run_id,
                        "condition": run["condition"],
                        "model_id": run["model_id"],
                        "seed": run["verifier_seed"],
                        "input_trace_sha256": run["trace_sha256"],
                        "input_config_sha256": run["config_sha256"],
                    }
                )
            report.update(manifest["diagnostics"])
        except Exception as error:
            report["status"] = "INVALID"
            report["error"] = f"{type(error).__name__}: {error}"
            errors.append({"run_id": run_id, "error": report["error"]})
        run_reports.append(report)
    dependency_reports = []
    for dependency in (registry.get("dependencies") or {}).get(
        "evidence_sharing", []
    ):
        try:
            dependency_reports.append(
                _validate_evidence_sharing_dependency(dependency)
            )
        except Exception as error:
            report = {
                "run_id": dependency.get("run_id"),
                "status": "INVALID",
                "error": f"{type(error).__name__}: {error}",
            }
            dependency_reports.append(report)
            errors.append(
                {
                    "run_id": dependency.get("run_id"),
                    "error": report["error"],
                }
            )
    dual_axis_root = (registry.get("dependencies") or {}).get(
        "dual_axis_root"
    )
    dual_axis_sha = (registry.get("dependencies") or {}).get(
        "dual_axis_manifest_sha256"
    )
    if dual_axis_root and dual_axis_sha:
        dual_axis_manifest = Path(str(dual_axis_root)) / "subset_manifest.json"
        dual_axis_valid = (
            dual_axis_manifest.exists()
            and sha256_file(dual_axis_manifest) == str(dual_axis_sha)
        )
        dependency_reports.append(
            {
                "run_id": "dual_axis",
                "status": "VALID" if dual_axis_valid else "INVALID",
                "manifest_path": str(dual_axis_manifest),
                "manifest_sha256": dual_axis_sha,
            }
        )
        if not dual_axis_valid:
            dependency_reports[-1]["error"] = (
                "dual-axis subset manifest SHA256 mismatch"
            )
            errors.append(
                {
                    "run_id": "dual_axis",
                    "error": "dual-axis subset manifest SHA256 mismatch",
                }
            )
    integrity = {
        "status": "VALID" if not errors else "INVALID",
        "registry_version": registry.get("version"),
        "run_count": len(registry.get("runs", [])),
        "valid_run_count": len(canonical_by_run),
        "errors": errors,
        "runs": run_reports,
        "dependencies": dependency_reports,
        "canonical_record_count": len(canonical_manifest),
        "canonical_record_manifest": canonical_manifest,
    }
    return canonical_by_run, integrity


def _proposal_index(row: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(item["id"]): dict(item)
        for item in (row.get("adjudication") or {}).get("evidence_proposals", [])
        if isinstance(item, Mapping) and item.get("id")
    }


def _source_evidence_index(
    row: Mapping[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    result = {}
    for source, hypothesis in (row.get("hypotheses") or {}).items():
        evidence = ((hypothesis or {}).get("evidence_bundle") or {}).get(
            "evidence", []
        )
        for item in evidence or []:
            if not isinstance(item, Mapping):
                continue
            identifier = str(
                item.get("evidence_id") or item.get("local_id") or ""
            )
            if identifier:
                result[(str(source), identifier)] = dict(item)
    return result


def _canonical_member(
    identifiers: Sequence[str],
    proposals: Mapping[str, Mapping[str, Any]],
) -> str:
    def key(identifier: str) -> tuple[int, str, str]:
        text = str((proposals.get(identifier) or {}).get("text") or "")
        return (
            -len(text),
            hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest(),
            identifier,
        )

    return sorted(identifiers, key=key)[0]


def _atomic_from_proposal(
    row: Mapping[str, Any],
    *,
    evidence_id: str,
    canonical: str,
    member_ids: Sequence[str],
    proposals: Mapping[str, Mapping[str, Any]],
    source_evidence: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    proposal = proposals[canonical]
    member_sources = sorted(
        {
            str((proposals.get(identifier) or {}).get("source") or "")
            for identifier in member_ids
            if proposals.get(identifier)
        }
    )
    source_evidence_refs = sorted(
        {
            (
                str((proposals.get(identifier) or {}).get("source") or ""),
                str(
                    (proposals.get(identifier) or {}).get(
                        "source_evidence_id"
                    )
                    or ""
                ),
            )
            for identifier in member_ids
            if (proposals.get(identifier) or {}).get("source_evidence_id")
        }
    )
    source_evidence_ids = sorted(
        {source_id for _, source_id in source_evidence_refs}
    )
    groundings = []
    for source, source_id in source_evidence_refs:
        original = source_evidence.get((source, source_id)) or {}
        groundings.extend(deepcopy(original.get("groundings") or []))
    canonical_source = str(proposal.get("source") or "")
    canonical_source_id = str(proposal.get("source_evidence_id") or "")
    canonical_original = source_evidence.get(
        (canonical_source, canonical_source_id)
    ) or {}
    conditions = {
        str(key): deepcopy(value)
        for key, value in (canonical_original.get("metadata") or {}).items()
        if str(key) != "local_id"
    }
    return {
        "evidence_id": evidence_id,
        "text": str(proposal.get("text") or ""),
        "dimension": str(proposal.get("dimension") or ""),
        "evidence_type": str(
            proposal.get("evidence_type") or "VISUAL_FACT"
        ),
        "proposed_by": member_sources,
        "metadata": {
            "canonical_proposal_id": canonical,
            "member_ids": list(member_ids),
            "source_evidence_ids": source_evidence_ids,
            "groundings": groundings,
            **conditions,
        },
    }


def source_private_evidence(
    row: Mapping[str, Any],
    source: str,
) -> list[dict[str, Any]]:
    if source not in SOURCES:
        raise ValueError(f"unknown source: {source}")
    adjudication = row.get("adjudication") or {}
    proposals = _proposal_index(row)
    source_evidence = _source_evidence_index(row)
    fusion_map = adjudication.get("evidence_fusion_map") or {}
    pool = []
    represented: set[str] = set()
    for evidence_id, group in sorted(fusion_map.items()):
        if not isinstance(group, Mapping):
            continue
        members = [
            str(identifier)
            for identifier in group.get("member_ids", [])
            if str((proposals.get(str(identifier)) or {}).get("source") or "")
            == source
        ]
        if not members:
            continue
        represented.update(members)
        canonical = str(group.get("canonical_proposal_id") or "")
        if canonical not in members:
            canonical = _canonical_member(members, proposals)
        pool.append(
            _atomic_from_proposal(
                row,
                evidence_id=str(evidence_id),
                canonical=canonical,
                member_ids=members,
                proposals=proposals,
                source_evidence=source_evidence,
            )
        )
    for identifier, proposal in sorted(proposals.items()):
        if identifier in represented or str(proposal.get("source") or "") != source:
            continue
        pool.append(
            _atomic_from_proposal(
                row,
                evidence_id=f"AE_{stable_digest(row.get('sample_id'), source, identifier)[:12]}",
                canonical=identifier,
                member_ids=[identifier],
                proposals=proposals,
                source_evidence=source_evidence,
            )
        )
    return sorted(
        pool,
        key=lambda item: stable_digest(
            row.get("sample_id"),
            source,
            item["evidence_id"],
        ),
    )


def shared_atomic_evidence(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    return deepcopy((row.get("adjudication") or {}).get("atomic_evidence") or [])


def anonymize_evidence(
    evidence: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    ordered = sorted(
        (deepcopy(dict(item)) for item in evidence),
        key=lambda item: stable_digest(
            item.get("text"),
            item.get("dimension"),
            item.get("evidence_type"),
            item.get("evidence_id"),
        ),
    )
    id_map = {}
    for index, item in enumerate(ordered, 1):
        original = str(item.get("evidence_id") or "")
        anonymous = f"AE{index}"
        id_map[original] = anonymous
        item["evidence_id"] = anonymous
        metadata = dict(item.get("metadata") or {})
        metadata["original_atomic_evidence_id"] = original
        item["metadata"] = metadata
        item["proposed_by"] = []
    return ordered, id_map


def evidence_document(item: Mapping[str, Any]) -> str:
    return " ".join(
        [
            str(item.get("text") or ""),
            str(item.get("dimension") or ""),
            str(item.get("evidence_type") or ""),
        ]
    ).strip()


def tokenize_bm25(text: str) -> list[str]:
    return _TERM_RE.findall(str(text or "").lower())


@dataclass(frozen=True)
class BM25Index:
    document_count: int
    average_document_length: float
    document_frequency: dict[str, int]
    corpus_sha256: str
    k1: float = BM25_K1
    b: float = BM25_B

    @classmethod
    def build(
        cls,
        evidence_items: Iterable[Mapping[str, Any]],
        *,
        k1: float = BM25_K1,
        b: float = BM25_B,
    ) -> "BM25Index":
        documents = sorted(
            {
                evidence_document(item)
                for item in evidence_items
                if evidence_document(item)
            }
        )
        if not documents:
            raise ValueError("BM25 corpus is empty")
        tokenized = [tokenize_bm25(document) for document in documents]
        frequencies: Counter[str] = Counter()
        for terms in tokenized:
            frequencies.update(set(terms))
        return cls(
            document_count=len(documents),
            average_document_length=statistics.fmean(
                len(terms) for terms in tokenized
            ),
            document_frequency=dict(sorted(frequencies.items())),
            corpus_sha256=digest_payload(documents),
            k1=k1,
            b=b,
        )

    def score(self, query: str, document: str) -> float:
        query_terms = tokenize_bm25(query)
        terms = tokenize_bm25(document)
        if not terms or not query_terms:
            return 0.0
        counts = Counter(terms)
        length_norm = 1.0 - self.b + self.b * (
            len(terms) / self.average_document_length
        )
        score = 0.0
        for term in query_terms:
            frequency = counts.get(term, 0)
            if not frequency:
                continue
            document_frequency = self.document_frequency.get(term, 0)
            idf = math.log(
                1.0
                + (
                    self.document_count - document_frequency + 0.5
                )
                / (document_frequency + 0.5)
            )
            score += idf * (
                frequency * (self.k1 + 1.0)
            ) / (frequency + self.k1 * length_norm)
        return score

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_count": self.document_count,
            "average_document_length": self.average_document_length,
            "document_frequency": self.document_frequency,
            "corpus_sha256": self.corpus_sha256,
            "k1": self.k1,
            "b": self.b,
            "query_fields": ["complete_clause_text"],
            "document_fields": ["text", "dimension", "evidence_type"],
            "forbidden_fields": [
                "source",
                "method",
                "answer",
                "gold",
                "correctness",
                "original_verdict",
            ],
        }


class TokenCounter:
    def __init__(self, revision: str):
        self.revision = revision
        self.basis = "tokenizer_estimated"
        self._encode: Callable[[str], Sequence[Any]]
        if revision == "utf8_bytes_div4_v1":
            self._encode = lambda text: range(
                max(1, math.ceil(len(text.encode("utf-8")) / 4))
            )
        elif revision == "whitespace_v1":
            self._encode = lambda text: str(text).split()
        elif revision.startswith("tiktoken:"):
            import tiktoken

            encoding = tiktoken.get_encoding(revision.split(":", 1)[1])
            self._encode = encoding.encode
        elif revision.startswith("hf:"):
            from transformers import AutoTokenizer

            specification = revision.split(":", 1)[1]
            model, _, pinned_revision = specification.partition("@")
            tokenizer = AutoTokenizer.from_pretrained(
                model,
                revision=pinned_revision or None,
            )
            self._encode = tokenizer.encode
        else:
            raise ValueError(f"unsupported tokenizer revision: {revision}")

    def count(self, text: str) -> int:
        return len(self._encode(str(text)))


def _combination_key(
    items: Sequence[Mapping[str, Any]],
) -> str:
    return stable_digest(
        *[
            stable_digest(
                item.get("text"),
                item.get("dimension"),
                item.get("evidence_type"),
                item.get("evidence_id"),
            )
            for item in items
        ]
    )


def _best_combinations_by_band(
    evidence: Sequence[Mapping[str, Any]],
    *,
    q: int,
    clause_text: str,
    bm25: BM25Index,
    token_count: Callable[[Sequence[Mapping[str, Any]]], int],
    band_width: int,
) -> dict[int, list[dict[str, Any]]]:
    candidates: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for combination in itertools.combinations(evidence, q):
        score = sum(
            bm25.score(clause_text, evidence_document(item))
            for item in combination
        )
        tokens = token_count(combination)
        band = tokens // band_width
        candidates[band].append(
            {
                "evidence": [deepcopy(dict(item)) for item in combination],
                "score": score,
                "tokens": tokens,
                "digest": _combination_key(combination),
            }
        )
    result = {}
    for band, rows in candidates.items():
        highest = max(row["score"] for row in rows)
        result[band] = sorted(
            (
                row
                for row in rows
                if math.isclose(row["score"], highest, abs_tol=1e-12)
            ),
            key=lambda row: (row["tokens"], row["digest"]),
        )
    return result


def match_quantity_control(
    local: Sequence[Mapping[str, Any]],
    shared: Sequence[Mapping[str, Any]],
    *,
    clause_text: str,
    bm25: BM25Index,
    local_token_count: Callable[[Sequence[Mapping[str, Any]]], int],
    shared_token_count: Callable[[Sequence[Mapping[str, Any]]], int],
    band_width: int = TOKEN_BAND_WIDTH,
) -> dict[str, Any]:
    maximum_q = min(len(local), len(shared))
    for q in range(maximum_q, 0, -1):
        local_by_band = _best_combinations_by_band(
            local,
            q=q,
            clause_text=clause_text,
            bm25=bm25,
            token_count=local_token_count,
            band_width=band_width,
        )
        shared_by_band = _best_combinations_by_band(
            shared,
            q=q,
            clause_text=clause_text,
            bm25=bm25,
            token_count=shared_token_count,
            band_width=band_width,
        )
        common_bands = sorted(set(local_by_band) & set(shared_by_band))
        pairs = []
        for band in common_bands:
            for local_row in local_by_band[band]:
                for shared_row in shared_by_band[band]:
                    pairs.append(
                        {
                            "q": q,
                            "token_band": band,
                            "local": local_row,
                            "shared": shared_row,
                            "total_score": (
                                local_row["score"] + shared_row["score"]
                            ),
                            "token_difference": abs(
                                local_row["tokens"] - shared_row["tokens"]
                            ),
                            "digest": stable_digest(
                                local_row["digest"], shared_row["digest"]
                            ),
                        }
                    )
        if pairs:
            return sorted(
                pairs,
                key=lambda row: (
                    -row["total_score"],
                    row["token_difference"],
                    row["digest"],
                ),
            )[0]
    local_tokens = local_token_count(())
    shared_tokens = shared_token_count(())
    local_band = local_tokens // band_width
    shared_band = shared_tokens // band_width
    if local_band != shared_band:
        raise ValueError("empty Local/Shared prompts do not share a token band")
    return {
        "q": 0,
        "token_band": local_band,
        "local": {
            "evidence": [],
            "score": 0.0,
            "tokens": local_tokens,
            "digest": "",
        },
        "shared": {
            "evidence": [],
            "score": 0.0,
            "tokens": shared_tokens,
            "digest": "",
        },
        "total_score": 0.0,
        "token_difference": 0,
        "digest": stable_digest(clause_text, "NO_EVIDENCE_MATCH"),
        "no_evidence_reason": "NO_EVIDENCE_MATCH",
    }


def select_candidate_answer(
    sample_id: str,
    candidate_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    answer_statuses: dict[str, str] = {}
    for record in candidate_records:
        answer = normalize_answer(record.get("answer"))
        status = str(record.get("status") or "NEI").upper()
        if not answer:
            continue
        if status not in STATUS_RANK:
            raise ValueError(f"unknown bundle status: {status}")
        current = answer_statuses.get(answer)
        if current is None or STATUS_RANK[status] > STATUS_RANK[current]:
            answer_statuses[answer] = status
    if not answer_statuses:
        raise ValueError("candidate arbitration requires one active answer")
    best_rank = max(STATUS_RANK[value] for value in answer_statuses.values())
    tied = sorted(
        answer
        for answer, status in answer_statuses.items()
        if STATUS_RANK[status] == best_rank
    )
    final_answer = min(
        tied,
        key=lambda answer: stable_digest(sample_id, answer),
    )
    return {
        "final_answer": final_answer,
        "selected_status": answer_statuses[final_answer],
        "answer_statuses": dict(sorted(answer_statuses.items())),
        "tied_answers": tied,
        "forced_choice_used": (
            len(tied) > 1 or best_rank <= STATUS_RANK["NEI"]
        ),
        "would_trigger_all_invalid_audit": best_rank == STATUS_RANK["INVALID"],
        "tie_break": "sha256_sample_answer" if len(tied) > 1 else None,
    }


def majority_record(
    row: Mapping[str, Any],
    *,
    run: Mapping[str, Any],
) -> dict[str, Any]:
    slots = candidate_slots(row)
    votes = [str(slot["answer"]) for slot in slots if slot.get("answer")]
    counts = Counter(votes)
    no_vote = not counts
    highest = max(counts.values()) if counts else 0
    tied_answers = sorted(
        answer for answer, count in counts.items() if count == highest
    )
    tie = len(tied_answers) >= 2
    if no_vote:
        final_answer = None
    elif tie:
        digest = stable_digest(
            row.get("sample_id"),
            run["model_id"],
            run["candidate_seed"],
            13,
        )
        final_answer = tied_answers[int(digest, 16) % len(tied_answers)]
    else:
        final_answer = tied_answers[0]
    gold = normalize_answer(row.get("gold_answer"))
    return {
        "sample_id": str(row.get("sample_id") or ""),
        "model_id": str(run["model_id"]),
        "seed": run["candidate_seed"],
        "condition": "majority",
        "run_id": str(run["run_id"]),
        "candidate_id": [slot["candidate_id"] for slot in slots],
        "candidate_slots": slots,
        "vote_counts": dict(sorted(counts.items())),
        "tied_answers": tied_answers if tie else [],
        "tie": tie,
        "no_vote": no_vote,
        "final_answer": final_answer,
        "gold_answer": gold,
        "correct": bool(final_answer and final_answer == gold),
        "input_trace_sha256": run["trace_sha256"],
        "input_config_sha256": run["config_sha256"],
        "tie_break": (
            "sha256(sample_id|model_id|candidate_seed|13)"
            if tie
            else None
        ),
    }


def summarize_majority(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(records)
    if not total:
        raise ValueError("majority summary requires records")
    tie_count = sum(bool(row.get("tie")) for row in records)
    no_vote_count = sum(bool(row.get("no_vote")) for row in records)
    correct = sum(bool(row.get("correct")) for row in records)
    by_run = {}
    for run_id in sorted({str(row["run_id"]) for row in records}):
        subset = [row for row in records if row["run_id"] == run_id]
        by_run[run_id] = {
            "item_count": len(subset),
            "tie_count": sum(bool(row.get("tie")) for row in subset),
            "tie_rate": statistics.fmean(bool(row.get("tie")) for row in subset),
            "no_vote_count": sum(bool(row.get("no_vote")) for row in subset),
            "no_vote_rate": statistics.fmean(
                bool(row.get("no_vote")) for row in subset
            ),
            "majority_accuracy": statistics.fmean(
                bool(row.get("correct")) for row in subset
            ),
        }
    return {
        "item_count": total,
        "tie_count": tie_count,
        "tie_rate": tie_count / total,
        "no_vote_count": no_vote_count,
        "no_vote_rate": no_vote_count / total,
        "majority_correct": correct,
        "majority_accuracy": correct / total,
        "by_run": by_run,
    }


def summarize_usage(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[
            (
                str(row.get("condition") or ""),
                str(row.get("token_basis") or "missing"),
            )
        ].append(row)
    output = {}
    for (condition, basis), rows in sorted(grouped.items()):
        key = f"{condition}::{basis}"
        output[key] = {
            "condition": condition,
            "token_basis": basis,
            "N": len(rows),
        }
        for field in ("evidence_item_count", "input_tokens", "output_tokens"):
            values = [
                float(row[field])
                for row in rows
                if row.get(field) is not None
            ]
            missing_count = len(rows) - len(values)
            if not values:
                output[key][field] = {
                    "missing_count": missing_count,
                    "mean": None,
                    "median": None,
                    "p95": None,
                }
                continue
            ordered = sorted(values)
            p95_index = min(
                len(ordered) - 1,
                max(0, math.ceil(0.95 * len(ordered)) - 1),
            )
            output[key][field] = {
                "missing_count": missing_count,
                "mean": statistics.fmean(values),
                "median": statistics.median(values),
                "p95": ordered[p95_index],
            }
    return output


def selection_metrics(
    rows: Sequence[Mapping[str, Any]],
    gold_by_sample: Mapping[str, str] | None = None,
) -> dict[str, dict[str, float]]:
    result = {}
    for row in rows:
        sample_id = str(row.get("sample_id") or "")
        gold = normalize_answer(row.get("gold_answer"))
        if not gold and gold_by_sample is not None:
            gold = normalize_answer(gold_by_sample.get(sample_id))
        candidates = {
            str(answer)
            for answer in row.get("candidate_set", [])
            if normalize_answer(answer)
        }
        final_answer = normalize_answer(row.get("final_answer"))
        coverage = float(gold in candidates)
        accuracy = float(bool(gold) and final_answer == gold)
        if accuracy > coverage:
            raise ValueError(
                f"{sample_id} selects the gold answer outside Candidate Set"
            )
        result[sample_id] = {
            "coverage": coverage,
            "accuracy": accuracy,
            "regret": coverage - accuracy,
        }
    return result


def bootstrap_indices(
    sample_count: int,
    *,
    replicates: int = 10_000,
    seed: int = 13,
) -> list[list[int]]:
    import random

    if sample_count <= 0:
        raise ValueError("bootstrap sample_count must be positive")
    randomizer = random.Random(seed)
    return [
        [randomizer.randrange(sample_count) for _ in range(sample_count)]
        for _ in range(replicates)
    ]


def _linear_quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("quantile requires values")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * probability
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return ordered[lower_index]
    fraction = position - lower_index
    return (
        ordered[lower_index] * (1.0 - fraction)
        + ordered[upper_index] * fraction
    )


def bootstrap_delta(
    per_sample_delta: Mapping[str, float],
    *,
    replicates: int = 10_000,
    seed: int = 13,
    draw_indices: Sequence[Sequence[int]] | None = None,
) -> tuple[dict[str, Any], list[float]]:
    sample_ids = sorted(per_sample_delta)
    if not sample_ids:
        raise ValueError("bootstrap requires paired samples")
    values = [float(per_sample_delta[sample_id]) for sample_id in sample_ids]
    indices = (
        [list(row) for row in draw_indices]
        if draw_indices is not None
        else bootstrap_indices(
            len(values),
            replicates=replicates,
            seed=seed,
        )
    )
    if len(indices) != replicates:
        raise ValueError("bootstrap draw count does not match replicates")
    if any(len(row) != len(values) for row in indices):
        raise ValueError("bootstrap draw width does not match sample count")
    if any(index < 0 or index >= len(values) for row in indices for index in row):
        raise ValueError("bootstrap draw index is out of range")
    draws = [
        statistics.fmean(values[index] for index in row)
        for row in indices
    ]
    lower = _linear_quantile(draws, 0.025)
    upper = _linear_quantile(draws, 0.975)
    point = statistics.fmean(values)
    return (
        {
            "point_delta": point,
            "ci95": [lower, upper],
            "sample_count": len(sample_ids),
            "bootstrap_replicates": replicates,
            "bootstrap_seed": seed,
            "unit": "sample_id",
        },
        draws,
    )


def aligned_delta(
    left: Mapping[str, float],
    right: Mapping[str, float],
    *,
    comparison_id: str,
) -> dict[str, float]:
    if set(left) != set(right):
        missing_left = sorted(set(right) - set(left))
        missing_right = sorted(set(left) - set(right))
        raise ValueError(
            f"{comparison_id} sample mismatch; "
            f"missing_left={missing_left[:5]}, "
            f"missing_right={missing_right[:5]}"
        )
    return {
        sample_id: float(left[sample_id]) - float(right[sample_id])
        for sample_id in sorted(left)
    }
