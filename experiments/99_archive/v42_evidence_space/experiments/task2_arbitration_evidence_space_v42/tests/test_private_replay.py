import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pcb_aha.config import AHAConfig
from pcb_aha.contracts import (
    AnswerBundle,
    AtomicObservation,
    BundleStatus,
    ClauseLogic,
    ClauseStatus,
    DecisionStatus,
    OptionClause,
    QueryPolarity,
    SourceHypothesis,
)
from pcb_aha.vlm_client import JsonResponseError

from experiments.task2_arbitration_evidence_space_v42 import private_replay
from experiments.task2_arbitration_evidence_space_v42.private_replay import (
    merge_lane_bundles,
    parse_frozen_trace_row,
    run_private_adjudication,
    sha256_file,
    shared_case_from_trace,
    stable_hypotheses_digest,
    validate_source_trace,
)


def hypothesis(answer, *, abstain=False):
    return {
        "source": "ignored",
        "locked_answer": answer,
        "observations": [],
        "claims": [],
        "reason": "frozen",
        "provenance": {},
        "skill_ids": [],
        "skill_uses": [],
        "positive_ruleout_links": [],
        "abstain": abstain,
        "diagnostics": [],
    }


def clauses():
    return {
        answer: [{
            "clause_id": f"{answer}_CL1",
            "answer": answer,
            "text": f"Option {answer} proposition",
            "logic": "AND_REQUIRED",
        }]
        for answer in "ABCD"
    }


def blank_alignment(query_mode="SELECT_TRUE"):
    return {
        "query_mode": query_mode,
        "query_mode_reason": "model mode",
        "arguments": [],
        "alignments": {},
        "audit_changed": False,
        "audit_reason": "",
    }


def aligned(answer, observation_id, status="SUPPORTS", query_mode="SELECT_TRUE"):
    payload = blank_alignment(query_mode)
    argument_id = f"MODEL_{answer}"
    payload["arguments"] = [{
        "id": argument_id,
        "observation_ids": [observation_id],
        "dimension": "layout",
        "answer": answer,
        "clause_id": f"{answer}_CL1",
        "short_claim": f"evidence for {answer}",
    }]
    payload["alignments"] = {
        answer: {
            f"{answer}_CL1": {
                "status": status,
                "argument_ids": [argument_id],
            }
        }
    }
    return payload


def e_alignment(observation_id, statuses, query_mode="SELECT_TRUE"):
    payload = blank_alignment(query_mode)
    for answer, status in statuses.items():
        argument_id = f"MODEL_{answer}"
        payload["arguments"].append({
            "id": argument_id,
            "observation_ids": [observation_id],
            "dimension": "layout",
            "answer": answer,
            "clause_id": f"{answer}_CL1",
            "short_claim": f"evidence for {answer}",
        })
        payload["alignments"][answer] = {
            f"{answer}_CL1": {
                "status": status,
                "argument_ids": [argument_id],
            }
        }
    return payload


def trace_row(
    sample_id="s1",
    *,
    answers=("A", "B", "E"),
    query_mode="SELECT_TRUE",
    final_answer="A",
    decision_status="RESOLVED_BY_EVIDENCE",
    infrastructure_failure=False,
    observations=None,
    final_alignments=None,
    bundles=None,
):
    source_names = ("baseline", "raw", "skill")
    hypotheses = {
        source: hypothesis(answer, abstain=answer is None)
        for source, answer in zip(source_names, answers)
    }
    observations = observations if observations is not None else [
        {
            "observation_id": "AO_BASE",
            "text": "baseline-only observation",
            "dimension": "layout",
            "proposed_by": ["baseline"],
            "status": "VERIFIED",
            "visible_evidence": "baseline pixels",
        },
        {
            "observation_id": "AO_RAW",
            "text": "raw-only observation",
            "dimension": "layout",
            "proposed_by": ["raw"],
            "status": "VERIFIED",
            "visible_evidence": "raw pixels",
        },
        {
            "observation_id": "AO_SKILL",
            "text": "skill-only observation",
            "dimension": "layout",
            "proposed_by": ["skill"],
            "status": "VERIFIED",
            "visible_evidence": "skill pixels",
        },
    ]
    frozen_clauses = clauses()
    final_alignments = final_alignments or {
        "A": {"A_CL1": {"status": "SUPPORTS", "argument_ids": ["ARG1"]}},
        "B": {"B_CL1": {"status": "REFUTES", "argument_ids": ["ARG1"]}},
        "C": {"C_CL1": {"status": "REFUTES", "argument_ids": ["ARG1"]}},
        "D": {"D_CL1": {"status": "REFUTES", "argument_ids": ["ARG1"]}},
    }
    bundles = bundles or {
        "A": {
            "answer": "A", "status": "FULL", "supported_clause_ids": ["A_CL1"],
            "refuted_clause_ids": [], "unknown_clause_ids": [],
            "argument_ids": ["ARG1"], "e_gate_valid": False,
        },
        "B": {
            "answer": "B", "status": "INVALID", "supported_clause_ids": [],
            "refuted_clause_ids": ["B_CL1"], "unknown_clause_ids": [],
            "argument_ids": [], "e_gate_valid": False,
        },
        "E": {
            "answer": "E", "status": "INVALID", "supported_clause_ids": [],
            "refuted_clause_ids": [], "unknown_clause_ids": [],
            "argument_ids": [], "e_gate_valid": False,
        },
    }
    return {
        "sample_id": sample_id,
        "gold_answer": "A",
        "hypotheses": hypotheses,
        "decision": {
            "status": decision_status,
            "final_answer": final_answer,
            "evidence_status": decision_status,
            "forced_choice_used": False,
            "tied_answers": [],
            "diagnostics": {},
        },
        "adjudication": {
            "verified_observations": observations,
            "clauses": frozen_clauses,
            "query_mode": query_mode,
            "final_alignment": {
                "query_mode": query_mode,
                "arguments": [],
                "alignments": final_alignments,
            },
            "bundles": bundles,
            "diagnostics": {"infrastructure_failure": infrastructure_failure},
        },
    }


def sample(sample_id="s1"):
    return SimpleNamespace(
        sample_id=sample_id,
        question="Which proposition is correct?",
        options=[(answer, f"Option {answer} proposition") for answer in "ABCDE"],
        image_path=f"{sample_id}.png",
        answer="A",
        split="val",
        task="task2",
        question_type="choice",
    )


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.calls = []

    def json(self, **kwargs):
        self.calls.append(kwargs)
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(
            payload=outcome,
            retried=False,
            finish_reason="stop",
            diagnostics={},
        )

    def call_stats(self):
        return {"logical_calls": len(self.calls), "http_attempts": len(self.calls)}


class FrozenInputTests(unittest.TestCase):
    def test_digest_is_deterministic_and_hypothesis_mutation_changes_it(self):
        rows = [trace_row("s1"), trace_row("s2")]
        reordered_keys = json.loads(json.dumps(rows))
        reordered_keys[0] = dict(reversed(list(reordered_keys[0].items())))

        first = stable_hypotheses_digest(rows)
        second = stable_hypotheses_digest(reordered_keys)
        mutated = copy.deepcopy(rows)
        mutated[1]["hypotheses"]["raw"]["locked_answer"] = "C"

        self.assertEqual(first, second)
        self.assertNotEqual(first, stable_hypotheses_digest(mutated))

    def test_sha256_file_hashes_exact_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            path.write_bytes(b"one\ntwo\n")

            self.assertEqual(
                sha256_file(path), hashlib.sha256(b"one\ntwo\n").hexdigest(),
            )

    def test_parser_rehydrates_frozen_contract_types_without_recomputing(self):
        parsed = parse_frozen_trace_row(trace_row())

        self.assertIsInstance(parsed.hypotheses["baseline"], SourceHypothesis)
        self.assertIsInstance(parsed.verified_observations[0], AtomicObservation)
        self.assertIsInstance(parsed.clauses["A"][0], OptionClause)
        self.assertIs(parsed.clauses["A"][0].logic, ClauseLogic.AND_REQUIRED)
        self.assertIs(parsed.query_mode, QueryPolarity.SELECT_TRUE)
        self.assertEqual(parsed.verified_observations[0].observation_id, "AO_BASE")

    def test_validation_accepts_legal_skill_abstention(self):
        rows = [trace_row("s1", answers=("A", "B", None))]

        validated = validate_source_trace(
            rows, [sample("s1")], "abc", "abc", limit=1,
        )

        self.assertEqual([row["sample_id"] for row in validated], ["s1"])

    def test_validation_rejects_sha_order_count_and_hypothesis_failures(self):
        valid_rows = [trace_row("s1"), trace_row("s2")]
        manifest = [sample("s1"), sample("s2")]
        cases = {}
        cases["SHA"] = (valid_rows, manifest, "expected", "actual", 2)
        cases["order"] = (list(reversed(valid_rows)), manifest, None, "actual", 2)
        cases["count"] = (valid_rows[:1], manifest, None, "actual", 2)
        missing = copy.deepcopy(valid_rows)
        del missing[0]["hypotheses"]["raw"]
        cases["hypotheses"] = (missing, manifest, None, "actual", 2)
        null_raw = copy.deepcopy(valid_rows)
        null_raw[0]["hypotheses"]["raw"]["locked_answer"] = None
        cases["locked_answer"] = (null_raw, manifest, None, "actual", 2)
        illegal_skill = copy.deepcopy(valid_rows)
        illegal_skill[0]["hypotheses"]["skill"]["locked_answer"] = None
        illegal_skill[0]["hypotheses"]["skill"]["abstain"] = False
        cases["skill abstention"] = (illegal_skill, manifest, None, "actual", 2)

        for label, arguments in cases.items():
            with self.subTest(label=label):
                with self.assertRaisesRegex(ValueError, label):
                    validate_source_trace(
                        arguments[0], arguments[1], arguments[2], arguments[3],
                        limit=arguments[4],
                    )


class SharedConversionTests(unittest.TestCase):
    def test_shared_conversion_emits_complete_occurrence_verdicts(self):
        row = trace_row(answers=("A", "B", None))

        case = shared_case_from_trace(row)

        self.assertEqual(case.candidate_answers, (("baseline", "A"), ("raw", "B")))
        self.assertEqual(
            [(item.source, item.answer) for item in case.candidate_verdicts],
            list(case.candidate_answers),
        )
        self.assertIs(case.candidate_verdicts[0].proposition_status, ClauseStatus.SUPPORTS)
        self.assertIs(case.candidate_verdicts[1].proposition_status, ClauseStatus.REFUTES)

    def test_shared_conversion_preserves_unresolved_infrastructure_state(self):
        row = trace_row(
            answers=("A", "B", None),
            final_answer=None,
            decision_status="UNRESOLVED",
            infrastructure_failure=True,
        )

        case = shared_case_from_trace(row)

        self.assertTrue(case.unresolved)
        self.assertTrue(case.infrastructure_failure)
        self.assertIsNone(case.final_answer)

    def test_shared_conversion_rejects_resolved_infrastructure_inconsistency(self):
        row = trace_row(infrastructure_failure=True)

        with self.assertRaisesRegex(ValueError, "infrastructure_failure"):
            shared_case_from_trace(row)

    def test_e_explicit_disproof_uses_frozen_query_direction(self):
        for mode, status in (
            ("SELECT_TRUE", "SUPPORTS"),
            ("SELECT_FALSE", "REFUTES"),
        ):
            with self.subTest(mode=mode):
                row = trace_row(
                    answers=("E", "E", None),
                    query_mode=mode,
                    final_answer=None,
                    decision_status="UNRESOLVED",
                    final_alignments={
                        "A": {"A_CL1": {"status": status, "argument_ids": ["ARG1"]}},
                    },
                    bundles={
                        "E": {
                            "answer": "E", "status": "INVALID",
                            "supported_clause_ids": [], "refuted_clause_ids": [],
                            "unknown_clause_ids": [], "argument_ids": [],
                            "e_gate_valid": False,
                        },
                    },
                )

                case = shared_case_from_trace(row)

                self.assertTrue(all(
                    verdict.e_gate_explicit_disproof
                    for verdict in case.candidate_verdicts
                ))


class BundleMergeTests(unittest.TestCase):
    def test_duplicate_answer_merge_uses_best_status_and_one_lane_maximum(self):
        lanes = [
            ("baseline", AnswerBundle(
                "A", BundleStatus.FULL, ["A_CL1"], [], [], ["B1", "B2"],
            )),
            ("raw", AnswerBundle(
                "A", BundleStatus.PARTIAL, ["A_CL1"], [], [], ["R1", "R2", "R3"],
            )),
            ("skill", AnswerBundle(
                "A", BundleStatus.FULL, ["A_CL1"], [], [], ["S1"],
            )),
        ]

        merged = merge_lane_bundles(lanes)["A"]

        self.assertIs(merged.status, BundleStatus.FULL)
        self.assertEqual(merged.argument_ids, ["B1", "B2"])
        self.assertNotEqual(len(merged.argument_ids), 6)


class PrivateReplayTests(unittest.TestCase):
    def test_lane_source_identity_is_not_encoded_in_alignment_argument_ids(self):
        row = trace_row(
            answers=("A", "B", None),
            observations=[
                {
                    "observation_id": "AO1",
                    "text": "two vertical pins are visible",
                    "dimension": "layout",
                    "proposed_by": ["baseline"],
                    "status": "VERIFIED",
                    "visible_evidence": "pixels",
                },
                {
                    "observation_id": "AO2",
                    "text": "a rectangular body is visible",
                    "dimension": "shape",
                    "proposed_by": ["raw"],
                    "status": "VERIFIED",
                    "visible_evidence": "pixels",
                },
            ],
        )
        client = FakeClient([
            aligned("A", "AO1"), aligned("A", "AO1"),
            blank_alignment(), blank_alignment(),
        ])

        private_replay.run_private_adjudication(
            client, sample(), row, AHAConfig(), "trace-sha",
        )

        baseline_audit_prompt = client.calls[1]["prompt"]
        raw_audit_prompt = client.calls[3]["prompt"]
        self.assertNotIn("BASELINE_ARG", baseline_audit_prompt)
        self.assertNotIn("RAW_ARG", raw_audit_prompt)
        self.assertIn('"argument_id": "ARG1"', baseline_audit_prompt)

    def test_private_views_never_cross_lanes_and_zero_evidence_lane_remains(self):
        row = trace_row(
            answers=("A", "B", None),
            observations=[{
                "observation_id": "AO_BASE",
                "text": "baseline-only observation",
                "dimension": "layout",
                "proposed_by": ["baseline"],
                "status": "VERIFIED",
                "visible_evidence": "pixels",
            }],
        )
        client = FakeClient([
            aligned("A", "AO_BASE"),
            aligned("A", "AO_BASE"),
            blank_alignment(),
            blank_alignment(),
        ])

        _, private_trace, case = run_private_adjudication(
            client, sample(), row, AHAConfig(), "trace-sha",
        )

        self.assertEqual(len(private_trace["lanes"]), 2)
        baseline_lane, raw_lane = private_trace["lanes"]
        self.assertEqual(baseline_lane["private_evidence_ids"], ["AO_BASE"])
        self.assertEqual(raw_lane["private_evidence_ids"], [])
        self.assertNotIn("AO_BASE", client.calls[2]["prompt"])
        self.assertEqual(raw_lane["retained_bundle"]["argument_ids"], [])
        self.assertIs(case.candidate_verdicts[1].bundle_status, BundleStatus.INVALID)
        self.assertTrue(all("[Atomic Observations]" not in call["prompt"] for call in client.calls))
        self.assertTrue(all("verification" not in call["required_keys"] for call in client.calls[:4]))

    def test_query_mode_is_frozen_despite_opposite_model_output(self):
        row = trace_row(answers=("A", "A", None), query_mode="SELECT_TRUE")
        client = FakeClient([
            blank_alignment("SELECT_FALSE"),
            blank_alignment("SELECT_FALSE"),
            {"winner": "A", "observation": "forced", "reason": "only tied answer"},
        ])

        _, private_trace, case = run_private_adjudication(
            client, sample(), row, AHAConfig(), "trace-sha",
        )

        self.assertIs(case.query_mode, QueryPolarity.SELECT_TRUE)
        self.assertTrue(all(
            lane["diagnostics"]["query_mode_mismatch"]
            for lane in private_trace["lanes"]
        ))
        self.assertTrue(all(
            lane["final_alignment"]["query_mode"] == "SELECT_TRUE"
            for lane in private_trace["lanes"]
        ))

    def test_audit_uses_same_private_view_and_failure_retains_primary(self):
        row = trace_row(answers=("A", "B", None))
        client = FakeClient([
            aligned("A", "AO_BASE"),
            JsonResponseError("bad audit"),
            blank_alignment(),
            blank_alignment(),
        ])

        decision, private_trace, _ = run_private_adjudication(
            client, sample(), row, AHAConfig(), "trace-sha",
        )

        lane = private_trace["lanes"][0]
        self.assertEqual(lane["primary_alignment"], lane["final_alignment"])
        self.assertEqual(lane["diagnostics"]["alignment_audit_parse_failure_count"], 1)
        self.assertIn("AO_BASE", client.calls[0]["prompt"])
        self.assertIn("AO_BASE", client.calls[1]["prompt"])
        self.assertNotIn("AO_RAW", client.calls[0]["prompt"])
        self.assertNotIn("AO_RAW", client.calls[1]["prompt"])
        self.assertEqual(decision.final_answer, "A")

    def test_successful_audit_trace_preserves_audit_metadata(self):
        row = trace_row(answers=("A", "B", None))
        audited = aligned("A", "AO_BASE")
        audited["audit_changed"] = True
        audited["audit_reason"] = "confirmed primary"
        raw_audit = blank_alignment()
        raw_audit["audit_changed"] = False
        raw_audit["audit_reason"] = "no change"
        client = FakeClient([
            aligned("A", "AO_BASE"), audited,
            blank_alignment(), raw_audit,
        ])

        _, private_trace, _ = run_private_adjudication(
            client, sample(), row, AHAConfig(), "trace-sha",
        )

        audit_trace = private_trace["lanes"][0]["alignment_audit"]
        self.assertIn("audit_changed", audit_trace)
        self.assertTrue(audit_trace["audit_changed"])
        self.assertEqual(audit_trace["audit_reason"], "confirmed primary")

    def test_e_lane_full_and_explicit_disproof_are_recorded_separately(self):
        scenarios = (
            ({answer: "REFUTES" for answer in "ABCD"}, BundleStatus.FULL, False),
            ({"A": "SUPPORTS"}, BundleStatus.INVALID, True),
        )
        for statuses, expected_status, explicit_disproof in scenarios:
            with self.subTest(statuses=statuses):
                row = trace_row(answers=("E", "E", "E"))
                client = FakeClient([
                    e_alignment("AO_BASE", statuses),
                    e_alignment("AO_RAW", statuses),
                    e_alignment("AO_SKILL", statuses),
                ])

                _, private_trace, case = run_private_adjudication(
                    client, sample(), row, AHAConfig(), "trace-sha",
                )

                self.assertTrue(all(
                    verdict.bundle_status is expected_status
                    for verdict in case.candidate_verdicts
                ))
                self.assertTrue(all(
                    verdict.e_gate_explicit_disproof is explicit_disproof
                    for verdict in case.candidate_verdicts
                ))
                self.assertTrue(all(
                    lane["e_gate_explicit_disproof"] is explicit_disproof
                    for lane in private_trace["lanes"]
                ))

    def test_forced_prompt_has_no_frozen_observations_or_alignment(self):
        row = trace_row(answers=("A", "B", None))
        client = FakeClient([
            blank_alignment(), blank_alignment(),
            blank_alignment(), blank_alignment(),
            {"winner": None, "verification": {}, "observation": "", "reason": "tie"},
            {"winner": "B", "observation": "image comparison", "reason": "forced"},
        ])

        decision, private_trace, _ = run_private_adjudication(
            client, sample(), row, AHAConfig(), "trace-sha",
        )

        forced_prompt = client.calls[-1]["prompt"]
        self.assertIn("[Verified Evidence]\n[]", forced_prompt)
        self.assertIn("[Final Alignment]\n{}", forced_prompt)
        self.assertNotIn("baseline-only observation", forced_prompt)
        self.assertNotIn("raw-only observation", forced_prompt)
        self.assertEqual(decision.final_answer, "B")
        self.assertIn(decision.final_answer, private_trace["decision"]["tied_answers"])


if __name__ == "__main__":
    unittest.main()
