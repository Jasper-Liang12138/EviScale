from __future__ import annotations

import json
import importlib.util
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ANALYSIS_DIR = Path(__file__).parents[2] / "scripts/analysis"
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))


MODULE_PATH = (
    Path(__file__).parents[2]
    / "scripts/analysis/ccea_evidence_sharing.py"
)
SPEC = importlib.util.spec_from_file_location("evidence_sharing", MODULE_PATH)
assert SPEC and SPEC.loader
evidence_sharing = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evidence_sharing)

REPORT_PATH = (
    Path(__file__).parents[2]
    / "scripts/analysis/report_ccea_evidence_sharing.py"
)
REPORT_SPEC = importlib.util.spec_from_file_location(
    "evidence_sharing_report",
    REPORT_PATH,
)
assert REPORT_SPEC and REPORT_SPEC.loader
evidence_sharing_report = importlib.util.module_from_spec(REPORT_SPEC)
REPORT_SPEC.loader.exec_module(evidence_sharing_report)
RUNNER_PATH = (
    Path(__file__).parents[2]
    / "scripts/analysis/run_ccea_evidence_sharing.py"
)
RUNNER_SPEC = importlib.util.spec_from_file_location(
    "evidence_sharing_runner",
    RUNNER_PATH,
)
assert RUNNER_SPEC and RUNNER_SPEC.loader
evidence_sharing_runner = importlib.util.module_from_spec(RUNNER_SPEC)
RUNNER_SPEC.loader.exec_module(evidence_sharing_runner)

SEED_RUNNER_PATH = (
    Path(__file__).parents[2]
    / "scripts/analysis/run_ccea_evidence_sharing_seeds.py"
)
SEED_RUNNER_SPEC = importlib.util.spec_from_file_location(
    "evidence_sharing_seed_runner",
    SEED_RUNNER_PATH,
)
assert SEED_RUNNER_SPEC and SEED_RUNNER_SPEC.loader
evidence_sharing_seed_runner = importlib.util.module_from_spec(
    SEED_RUNNER_SPEC
)
SEED_RUNNER_SPEC.loader.exec_module(evidence_sharing_seed_runner)

SEED_REPORT_PATH = (
    Path(__file__).parents[2]
    / "scripts/analysis/report_ccea_evidence_sharing_seeds.py"
)
SEED_REPORT_SPEC = importlib.util.spec_from_file_location(
    "evidence_sharing_seed_report",
    SEED_REPORT_PATH,
)
assert SEED_REPORT_SPEC and SEED_REPORT_SPEC.loader
evidence_sharing_seed_report = importlib.util.module_from_spec(
    SEED_REPORT_SPEC
)
SEED_REPORT_SPEC.loader.exec_module(evidence_sharing_seed_report)
CHAIN_RUNNER_PATH = (
    Path(__file__).parents[2]
    / "scripts/analysis/run_ccea_evidence_sharing_shg_repeat.py"
)
CHAIN_RUNNER_SPEC = importlib.util.spec_from_file_location(
    "evidence_sharing_shg_repeat_runner",
    CHAIN_RUNNER_PATH,
)
assert CHAIN_RUNNER_SPEC and CHAIN_RUNNER_SPEC.loader
evidence_sharing_shg_repeat_runner = importlib.util.module_from_spec(
    CHAIN_RUNNER_SPEC
)
CHAIN_RUNNER_SPEC.loader.exec_module(evidence_sharing_shg_repeat_runner)


def _hypothesis(answer: str | None, evidence_id: str, text: str):
    return {
        "abstain": answer is None,
        "locked_answer": {"option_id": answer} if answer else None,
        "evidence_bundle": {
            "evidence": [
                {
                    "evidence_id": evidence_id,
                    "content": text,
                    "dimension": "shape",
                    "evidence_type": "VISUAL_FACT",
                    "groundings": [
                        {
                            "asset_id": "current:image",
                            "region_description": "component body",
                        }
                    ],
                }
            ]
        },
    }


def test_answer_only_candidates_are_anonymous_stable_and_keep_duplicates():
    row = {
        "sample_id": "sample-1",
        "hypotheses": {
            "baseline": _hypothesis("A", "B1", "square body"),
            "raw": _hypothesis("C", "R1", "four leads"),
            "skill": _hypothesis("C", "S1", "visible pin marker"),
        },
    }
    first = evidence_sharing.anonymous_candidates(row)
    second = evidence_sharing.anonymous_candidates(row)
    assert first == second
    assert sorted(item["answer"] for item in first) == ["A", "C", "C"]
    assert all(set(item) == {"candidate_id", "answer"} for item in first)
    assert all(
        source not in str(first).lower()
        for source in evidence_sharing.SOURCES
    )


def test_answer_only_validation_does_not_override_model_with_python_majority():
    candidates = [
        {"candidate_id": "cand_1", "answer": "A"},
        {"candidate_id": "cand_2", "answer": "C"},
        {"candidate_id": "cand_3", "answer": "C"},
    ]
    assert evidence_sharing.validate_voter_answer(
        {"answer": "A"},
        candidates,
    ) == "A"
    diagnostics = evidence_sharing.vote_diagnostics(candidates, "A")
    assert diagnostics["unique_majority_answer"] == "C"
    assert diagnostics["majority_compliant"] is False


def test_answer_only_prompt_contains_no_source_evidence_or_gold():
    system, prompt = evidence_sharing.answer_only_prompt(
        [
            {"candidate_id": "cand_1", "answer": "A"},
            {"candidate_id": "cand_2", "answer": "C"},
            {"candidate_id": "cand_3", "answer": "C"},
        ]
    )
    combined = f"{system}\n{prompt}".lower()
    for forbidden in (
        "baseline",
        "raw",
        "skill",
        "evidence",
        "gold",
        "question",
        "image",
    ):
        assert forbidden not in combined


def test_private_evidence_reconstruction_never_leaks_other_sources():
    row = {
        "sample_id": "sample-1",
        "hypotheses": {
            "baseline": _hypothesis("A", "B1", "square body"),
            "raw": _hypothesis("C", "R1", "four leads"),
            "skill": _hypothesis("C", "S1", "visible pin marker"),
        },
        "adjudication": {
            "evidence_proposals": [
                {
                    "id": "p_b",
                    "source": "baseline",
                    "source_evidence_id": "B1",
                    "text": "square body",
                    "dimension": "shape",
                    "evidence_type": "VISUAL_FACT",
                },
                {
                    "id": "p_r",
                    "source": "raw",
                    "source_evidence_id": "R1",
                    "text": "four leads",
                    "dimension": "pin_count",
                    "evidence_type": "VISUAL_FACT",
                },
            ],
            "evidence_fusion_map": {
                "AE1": {
                    "canonical_proposal_id": "p_r",
                    "member_ids": ["p_b", "p_r"],
                }
            },
        },
    }
    evidence, diagnostics = evidence_sharing.private_evidence(row, "baseline")
    assert len(evidence) == 1
    assert evidence[0]["text"] == "square body"
    assert evidence[0]["proposed_by"] == ["baseline"]
    assert evidence[0]["metadata"]["member_ids"] == ["p_b"]
    assert diagnostics["source"] == "baseline"
    assert "raw" not in str(evidence).lower()
    assert evidence[0]["evidence_id"] == "AE1"


def test_private_answer_aggregation_uses_best_status_without_source_votes():
    records = [
        {"source": "baseline", "answer": "A", "status": "PARTIAL"},
        {"source": "raw", "answer": "A", "status": "PARTIAL"},
        {"source": "skill", "answer": "C", "status": "FULL"},
    ]
    selected = evidence_sharing.select_private_answer("sample-1", records)
    assert selected["final_answer"] == "C"
    assert selected["answer_statuses"] == {"A": "PARTIAL", "C": "FULL"}
    assert selected["tied_answers"] == ["C"]


def test_private_tie_break_is_source_neutral_and_order_invariant():
    records = [
        {"source": "baseline", "answer": "A", "status": "FULL"},
        {"source": "raw", "answer": "C", "status": "FULL"},
    ]
    first = evidence_sharing.select_private_answer("sample-1", records)
    second = evidence_sharing.select_private_answer(
        "sample-1",
        list(reversed(records)),
    )
    assert first == second
    assert first["final_answer"] in {"A", "C"}
    assert sorted(first["tied_answers"]) == ["A", "C"]


def test_private_nei_selection_is_marked_as_forced():
    selected = evidence_sharing.select_private_answer(
        "sample-1",
        [{"source": "baseline", "answer": "A", "status": "NEI"}],
    )
    assert selected["final_answer"] == "A"
    assert selected["forced_choice_used"] is True
    assert selected["would_trigger_all_invalid_audit"] is False


def test_special_e_private_audit_requires_all_base_option_clauses():
    clauses = {
        answer: [
            {
                "clause_id": f"{answer}_CL1",
                "answer": answer,
                "text": answer,
                "logic": "ATOMIC",
            }
        ]
        for answer in "ABCDE"
    }
    assert evidence_sharing.required_clause_ids("A", clauses) == ["A_CL1"]
    assert evidence_sharing.required_clause_ids("E", clauses) == [
        "A_CL1",
        "B_CL1",
        "C_CL1",
        "D_CL1",
    ]


def test_shared_condition_preserves_cached_final_answer():
    row = {
        "sample_id": "sample-1",
        "hypotheses": {
            "baseline": _hypothesis("A", "B1", "square body"),
            "raw": _hypothesis("C", "R1", "four leads"),
            "skill": _hypothesis("C", "S1", "visible pin marker"),
        },
        "gold_answer": {"option_id": "C"},
        "adjudication": {
            "atomic_evidence": [{"evidence_id": "AE1"}],
            "bundles": {"C": {"status": "FULL"}},
            "clause_verdicts": {"C_CL1": {"truth": "ENTAILED"}},
        },
        "decision": {
            "status": "RESOLVED_BY_EVIDENCE",
            "final_answer": "C",
            "forced_choice_used": False,
        },
    }
    result = evidence_sharing_report.shared_condition_row(row)
    assert result["final_answer"] == "C"
    assert result["accuracy"] == 1
    assert result["coverage"] == 1
    assert result["selection_regret"] == 0
    assert result["replay_mode"] == "full_cached_shared_result"


def test_shared_runtime_row_does_not_read_or_copy_gold():
    row = {
        "sample_id": "sample-1",
        "gold_answer": {"option_id": "C"},
        "hypotheses": {
            "baseline": _hypothesis("A", "B1", "square body"),
            "raw": _hypothesis("C", "R1", "four leads"),
            "skill": _hypothesis("C", "S1", "visible pin marker"),
        },
        "decision": {"final_answer": "C", "forced_choice_used": False},
        "adjudication": {},
    }
    result = evidence_sharing.shared_result_row(row)
    assert result["final_answer"] == "C"
    assert "gold_answer" not in result
    assert "accuracy" not in result
    assert "coverage" not in result


def test_all_new_calls_use_one_fixed_model_configuration():
    assert evidence_sharing.MODEL_CONFIG == {
        "model": "qwen/qwen3-vl-30b-a3b-instruct",
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 13,
        "max_tokens": 1000,
        "retry_max_tokens": 4096,
        "max_inflight": 4,
    }


def test_runtime_runner_never_reads_gold_and_centralizes_model_calls():
    source = RUNNER_PATH.read_text(encoding="utf-8")
    assert "gold_answer" not in source
    assert source.count("client.generate_json(") == 1
    assert 'futures["shared_atomic_evidence"]' in source
    assert "shared_result_row," in source


def test_prompt_evidence_strips_private_provenance_fields():
    rows = [
        {
            "evidence_id": "AE1",
            "text": "square body",
            "dimension": "shape",
            "evidence_type": "VISUAL_FACT",
            "proposed_by": ["baseline"],
            "metadata": {
                "canonical_proposal_id": "p_b",
                "member_ids": ["p_b"],
                "source_evidence_ids": ["B1"],
                "groundings": [
                    {
                        "asset_id": "current:image",
                        "region_description": "component body",
                    }
                ],
            },
        }
    ]
    typed = evidence_sharing.prompt_evidence(rows)
    assert typed[0].proposed_by == []
    assert typed[0].metadata == {
        "groundings": [
            {
                "asset_id": "current:image",
                "region_description": "component body",
            }
        ]
    }
    assert "baseline" not in str(typed).lower()
    assert "source_evidence" not in str(typed).lower()


def test_prompt_evidence_keeps_transfer_conditions_without_source_identity():
    typed = evidence_sharing.prompt_evidence([
        {
            "evidence_id": "AE1",
            "text": "The current pin layout matches the historical pattern.",
            "dimension": "pin_layout",
            "evidence_type": "RAW_TRANSFER",
            "proposed_by": ["raw"],
            "metadata": {
                "original_atomic_evidence_id": "AE9",
                "canonical_proposal_id": "p_r",
                "member_ids": ["p_r"],
                "source_evidence_ids": ["R1"],
                "groundings": [
                    {
                        "asset_id": "current:image",
                        "region_description": "three vertical pins",
                    }
                ],
                "transfer_condition": "The current image has three vertical pins.",
                "transfer_limit": "Do not transfer when pin count differs.",
            },
        }
    ])
    assert typed[0].metadata["transfer_condition"]
    assert typed[0].metadata["transfer_limit"]
    assert typed[0].evidence_type == "TRANSFER_RELATION"
    assert "raw" not in str(typed).lower()


def test_prompt_evidence_anonymizes_skill_application_identity():
    typed = evidence_sharing.prompt_evidence([
        {
            "evidence_id": "AE1",
            "text": "The observed cues satisfy the procedure conditions.",
            "dimension": "function",
            "evidence_type": "SKILL_APPLICATION",
            "proposed_by": ["skill"],
            "metadata": {
                "skill_id": "simple-component-family-1234",
                "applicability": "APPLICABLE",
                "failure_boundary": "The package family differs.",
            },
        }
    ])
    assert typed[0].evidence_type == "PROCEDURE_APPLICATION"
    assert typed[0].metadata["procedure_id"]
    assert typed[0].metadata["failure_boundary"]
    assert "skill" not in str(typed).lower()
    assert "source_evidence" not in str(typed).lower()


def test_clause_verifier_protocol_uses_source_neutral_labels():
    text = evidence_sharing.source_neutral_verifier_text(
        "Check RAW_TRANSFER limits and SKILL_APPLICATION boundaries."
    )
    assert text == (
        "Check TRANSFER_RELATION limits and "
        "PROCEDURE_APPLICATION boundaries."
    )
    assert "raw" not in text.lower()
    assert "skill" not in text.lower()


def test_reporter_joins_gold_only_after_runtime_selection():
    condition = [{
        "sample_id": "sample-1",
        "final_answer": "C",
        "candidate_set": ["A", "C"],
        "candidate_disagreement": True,
        "decision": {},
    }]
    source = [{
        "sample_id": "sample-1",
        "gold_answer": {"answer_id": "C"},
        "hypotheses": {
            "baseline": _hypothesis("A", "B1", "square body"),
            "raw": _hypothesis("C", "R1", "four leads"),
            "skill": _hypothesis("C", "S1", "visible pin marker"),
        },
    }]
    result = evidence_sharing_report.attach_metrics(condition, source)
    assert result[0]["coverage"] == 1
    assert result[0]["accuracy"] == 1
    assert result[0]["selection_regret"] == 0


def test_real_shared_trace_reproduces_80_coverage_and_76_accuracy():
    trace = Path(
        "/work/home/EviScale/artifacts/staging/"
        "task2_eviscale_core_v6_eval100_704cc11/trace.jsonl"
    )
    if not trace.exists():
        return
    rows = [
        evidence_sharing_report.shared_condition_row(
            evidence_sharing.load_json(line)
        )
        for line in trace.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 100
    assert sum(row["coverage"] for row in rows) == 80
    assert sum(row["accuracy"] for row in rows) == 76
    assert sum(row["selection_regret"] for row in rows) == 4


def test_condition_summary_separates_all_and_covered_conflicts():
    rows = [
        {
            "coverage": 1,
            "accuracy": 1,
            "selection_regret": 0,
            "candidate_disagreement": True,
            "decision": {"forced_choice_used": False},
        },
        {
            "coverage": 0,
            "accuracy": 0,
            "selection_regret": 0,
            "candidate_disagreement": True,
            "decision": {"forced_choice_used": True},
        },
        {
            "coverage": 1,
            "accuracy": 0,
            "selection_regret": 1,
            "candidate_disagreement": False,
            "decision": {"forced_choice_used": False},
        },
    ]
    summary = evidence_sharing_report.summarize_condition(rows)
    assert summary["coverage"] == 2 / 3
    assert summary["accuracy"] == 1 / 3
    assert summary["selection_regret"] == 1 / 3
    assert summary["conditional_selection_accuracy"] == 1 / 2
    assert summary["conflict_resolution_accuracy"] == 1 / 2
    assert summary["covered_conflict_resolution_accuracy"] == 1.0
    assert summary["forced_choice_count"] == 1


def test_paired_transition_table_counts_all_four_cells():
    first = [
        {"sample_id": "a", "accuracy": 1},
        {"sample_id": "b", "accuracy": 1},
        {"sample_id": "c", "accuracy": 0},
        {"sample_id": "d", "accuracy": 0},
    ]
    second = [
        {"sample_id": "a", "accuracy": 1},
        {"sample_id": "b", "accuracy": 0},
        {"sample_id": "c", "accuracy": 1},
        {"sample_id": "d", "accuracy": 0},
    ]
    result = evidence_sharing_report.paired_transition(first, second)
    assert result["correct_to_correct"] == 1
    assert result["correct_to_wrong"] == 1
    assert result["wrong_to_correct"] == 1
    assert result["wrong_to_wrong"] == 1
    assert result["mcnemar_exact_p"] == 1.0


def test_bootstrap_difference_is_deterministic():
    first = [
        {"sample_id": "a", "accuracy": 1},
        {"sample_id": "b", "accuracy": 0},
        {"sample_id": "c", "accuracy": 0},
    ]
    second = [
        {"sample_id": "a", "accuracy": 1},
        {"sample_id": "b", "accuracy": 1},
        {"sample_id": "c", "accuracy": 0},
    ]
    one = evidence_sharing_report.paired_bootstrap_difference(
        first,
        second,
        "accuracy",
        repetitions=1000,
    )
    two = evidence_sharing_report.paired_bootstrap_difference(
        first,
        second,
        "accuracy",
        repetitions=1000,
    )
    assert one == two
    assert one["difference"] == 1 / 3


def test_seed_repeat_design_uses_five_unique_fixed_seeds():
    assert evidence_sharing_seed_runner.DEFAULT_SEEDS == (
        13,
        37,
        71,
        101,
        131,
    )
    assert len(set(evidence_sharing_seed_runner.DEFAULT_SEEDS)) == 5


def test_seed_aggregate_reports_mean_sd_and_t_interval():
    result = evidence_sharing_seed_report.aggregate_values(
        [0.72, 0.74, 0.75, 0.76, 0.78]
    )
    assert result["mean"] == 0.75
    assert result["standard_deviation"] > 0
    assert result["ci_low"] < result["mean"] < result["ci_high"]
    assert result["minimum"] == 0.72
    assert result["maximum"] == 0.78


def test_parallel_jsonl_append_keeps_every_row_valid(tmp_path):
    path = tmp_path / "calls.jsonl"
    payloads = [
        {"index": index, "text": "x" * 10000}
        for index in range(100)
    ]
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(
            lambda payload: evidence_sharing_runner._append_jsonl(
                path, payload
            ),
            payloads,
        ))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == len(payloads)
    assert {row["index"] for row in rows} == set(range(100))


def test_runner_starts_three_conditions_in_parallel():
    source = RUNNER_PATH.read_text(encoding="utf-8")
    assert "ThreadPoolExecutor(max_workers=3)" in source
    assert 'futures["answer_only"]' in source
    assert 'futures["private_evidence"]' in source
    assert 'futures["shared_atomic_evidence"]' in source


def test_seed_runner_forwards_frozen_trace_path_and_digest():
    source = SEED_RUNNER_PATH.read_text(encoding="utf-8")
    assert "--trace-in" in source
    assert "--expected-trace-sha256" in source


def test_shg_repeat_chain_waits_for_complete_frozen_trace():
    assert CHAIN_RUNNER_PATH.exists()
    source = CHAIN_RUNNER_PATH.read_text(encoding="utf-8")
    assert "WAITING_FOR_SOURCE_RECOVERY" in source
    assert "source trace must contain " in source
    assert "successful rows" in source
    assert "--expected-trace-sha256" in source


def test_shg_repeat_chain_canonicalizes_resumed_trace():
    rows = [
        {"sample_id": "a", "skipped": True},
        {
            "sample_id": "b",
            "hypotheses": {"baseline": {}},
            "decision": {"final_answer": "B"},
        },
        {
            "sample_id": "a",
            "hypotheses": {"baseline": {}},
            "decision": {"final_answer": "A"},
        },
    ]
    result = evidence_sharing_shg_repeat_runner._canonical_success_rows(
        rows, expected_count=2
    )
    assert [row["sample_id"] for row in result] == ["a", "b"]
