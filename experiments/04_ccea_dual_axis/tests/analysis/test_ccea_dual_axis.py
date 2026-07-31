from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).parents[2] / "scripts/analysis/run_ccea_dual_axis.py"
SPEC = importlib.util.spec_from_file_location("dual_axis", MODULE_PATH)
assert SPEC and SPEC.loader
dual_axis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dual_axis)

FORMAL_MODULE_PATH = (
    Path(__file__).parents[2]
    / "scripts/analysis/run_ccea_dual_axis_formal.py"
)
FORMAL_SPEC = importlib.util.spec_from_file_location(
    "dual_axis_formal",
    FORMAL_MODULE_PATH,
)
assert FORMAL_SPEC and FORMAL_SPEC.loader
dual_axis_formal = importlib.util.module_from_spec(FORMAL_SPEC)
FORMAL_SPEC.loader.exec_module(dual_axis_formal)


def test_only_six_configs_and_nineteen_subsets():
    subsets = dual_axis.source_subsets()
    assert len(subsets) == 19
    assert all(item["k_E"] >= 1 for item in subsets)
    assert all(set(item["evidence_sources"]).issubset(item["candidate_sources"]) for item in subsets)
    assert {item["config"] for item in subsets} == {
        "k1_e1", "k2_e1", "k2_e2", "k3_e1", "k3_e2", "k3_e3"
    }


def test_candidate_view_ignores_abstain_and_deduplicates():
    row = {
        "hypotheses": {
            "baseline": {"locked_answer": {"option_id": "A"}, "abstain": False},
            "raw": {"locked_answer": {"option_id": "A"}, "abstain": False},
            "skill": {"locked_answer": None, "abstain": True},
        }
    }
    answers, candidates = dual_axis.candidate_view(row, dual_axis.SOURCES)
    assert answers == {"baseline": "A", "raw": "A", "skill": None}
    assert candidates == {"A"}


def test_removed_decisive_evidence_downgrades_to_nei():
    adjudication = {
        "clauses": {
            "A": [{"clause_id": "A_CL1", "answer": "A", "text": "x", "logic": "ATOMIC"}]
        },
        "clause_verdicts": {
            "A_CL1": {
                "truth": "ENTAILED",
                "decisive_evidence_ids": ["AE1"],
                "opposing_evidence_ids": [],
                "rejected_evidence": [],
                "nei_reason": None,
            }
        },
    }
    clauses = dual_axis._clauses(adjudication)
    verdicts = dual_axis._subset_verdicts(adjudication, clauses, set())
    assert verdicts["A_CL1"]["truth"] == "NEI"
    assert verdicts["A_CL1"]["nei_reason"] == "SUBSET_EVIDENCE_REMOVED"


def test_full_cached_decision_is_preserved():
    row = {
        "sample_id": "x",
        "gold_answer": {"option_id": "A"},
        "hypotheses": {
            source: {"locked_answer": {"option_id": "A"}, "abstain": False}
            for source in dual_axis.SOURCES
        },
        "adjudication": {
            "atomic_evidence": [],
            "evidence_proposals": [],
            "evidence_fusion_map": {},
            "clauses": {},
            "clause_verdicts": {},
            "bundles": {"A": {"status": "FULL"}},
        },
        "decision": {
            "status": "RESOLVED_BY_EVIDENCE",
            "final_answer": "A",
            "evidence_status": "RESOLVED_BY_EVIDENCE",
        },
    }
    result = dual_axis.replay_row(row, dual_axis.SOURCES, dual_axis.SOURCES)
    assert result["full_cached_replay"] is True
    assert result["replay_mode"] == "full_cached_result"
    assert result["accuracy"] == 1


def test_summary_exposes_oracle_gap_and_trace_audit_scope():
    row = {
        "coverage": 1,
        "accuracy": 0,
        "selection_regret": 1,
        "candidate_complementarity": 0,
        "candidate_disagreement": 1,
        "candidate_count": 2,
        "decision": {"status": "UNRESOLVED", "forced_choice_used": False},
        "bundles": {},
        "clause_verdicts": {
            "CL1": {
                "truth": "NEI",
                "nei_reason": "SCHEMA_DOWNGRADE",
                "diagnostics": [],
            }
        },
        "evidence_diagnostics": {"proposal_count": 2},
        "evidence_pool": [{"evidence_id": "AE1"}],
        "audit_trace": {
            "available": True,
            "triggered": True,
            "recovered": True,
            "round_count": 2,
        },
    }
    summary = dual_axis.summarize_subset([row])
    assert summary["candidate_oracle"] == 1
    assert summary["oracle_gap"] == 1
    assert summary["clause_schema_downgrades"] == 1
    assert summary["audit_metric_scope"] == "original_full_trace_not_subset_recomputed"
    assert summary["audit_trigger_count"] == 1
    assert summary["audit_recovery_count"] == 1


def test_bootstrap_ci_is_deterministic():
    summaries = [{"accuracy": 0.2}, {"accuracy": 0.8}, {"accuracy": 0.5}]
    first = dual_axis._bootstrap_ci(summaries, "accuracy")
    second = dual_axis._bootstrap_ci(summaries, "accuracy")
    assert first == second
    assert first[0] <= sum(item["accuracy"] for item in summaries) / 3 <= first[1]


def test_formal_replay_uses_seven_unique_nonempty_evidence_subsets():
    assert len(dual_axis_formal.EVIDENCE_SUBSETS) == 7
    assert all(1 <= len(item) <= 3 for item in dual_axis_formal.EVIDENCE_SUBSETS)
    assert len(set(dual_axis_formal.EVIDENCE_SUBSETS)) == 7


def test_formal_row_reuses_verdicts_and_only_python_selects_singleton():
    row = {
        "sample_id": "sample-1",
        "gold_answer": {"option_id": "A"},
        "hypotheses": {
            "baseline": {
                "locked_answer": {"option_id": "A"},
                "abstain": False,
            },
            "raw": {"locked_answer": None, "abstain": True},
            "skill": {"locked_answer": None, "abstain": True},
        },
        "adjudication": {
            "clauses": {
                "A": [
                    {
                        "clause_id": "A_CL1",
                        "answer": "A",
                        "text": "visible feature",
                        "logic": "ATOMIC",
                    }
                ]
            },
            "semantic_spec": {
                "question": {
                    "polarity": "SELECT_TRUE",
                    "polarity_rule": "default_select_true",
                }
            },
            "audit_loop": {"round_count": 1, "retry_triggered": False},
            "grounded_all_invalid": False,
        },
    }
    cache = {
        "clause_verdicts": {
            "A_CL1": {
                "clause_id": "A_CL1",
                "truth": "ENTAILED",
                "decisive_evidence_ids": ["AE1"],
                "opposing_evidence_ids": [],
                "rejected_evidence": [],
                "nei_reason": None,
                "diagnostics": [],
            }
        },
        "evidence_pool": [
            {
                "evidence_id": "AE1",
                "text": "visible feature",
                "dimension": "shape",
            }
        ],
        "evidence_diagnostics": {"proposal_count": 1},
    }
    result = dual_axis_formal._formal_row(
        row,
        ["baseline"],
        ["baseline"],
        cache,
    )
    assert result["final_answer"] == "A"
    assert result["accuracy"] == 1
    assert result["replay_mode"] == "formal_clause_verifier_replay"
    assert result["vlm_selector_rerun"] is False
