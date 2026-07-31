import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

import pcb_aha.contracts as contracts
import pcb_aha.evidence_adjudication as adjudication
import pcb_aha.pipeline as pipeline
from pcb_aha import prompts
from pcb_aha.config import TokenBudgets
from pcb_aha.contracts import (
    AdmissionMode,
    AnswerBundle,
    BundleStatus,
    ClauseLogic,
    ClauseTruth,
    FailureBoundaryStatus,
    GateDecision,
    OptionClause,
    QueryPolarity,
    QuestionSemantics,
    ClauseAlignment,
    PrimaryEvidenceAlignment,
    SkillAdmissionAudit,
    SourceHypothesis,
)
from pcb_aha.experience_admission import (
    prepare_admitted_skill_cards,
    select_diverse_skills,
)
from pcb_aha.hypothesis_generation import request_baseline
from pcb_aha.reporting import summarize_results


class RetryAfterAuditContractTests(unittest.TestCase):
    def test_token_budgets_match_retry_after_audit_experiment(self):
        budgets = TokenBudgets()

        self.assertEqual(budgets.observation_normalization, 1600)
        self.assertEqual(budgets.observation_verification, 1600)
        self.assertEqual(budgets.alignment, 4096)
        self.assertFalse(hasattr(budgets, "scene_extraction"))
        self.assertFalse(hasattr(budgets, "evidence_cross_check"))
        self.assertEqual(budgets.contrastive, 1200)

    def test_all_rejected_skills_admit_retrieval_top1_as_audit_fallback(self):
        audits = [
            SkillAdmissionAudit(
                "rank2", GateDecision.REJECT, FailureBoundaryStatus.TRIGGERED,
                ["pin_layout"], "yes", "partial", 0.9, retrieval_rank=2,
            ),
            SkillAdmissionAudit(
                "rank1", GateDecision.REJECT, FailureBoundaryStatus.TRIGGERED,
                ["package_shape"], "no", "no", 0.1, retrieval_rank=1,
            ),
        ]

        selected = select_diverse_skills(audits, limit=3)

        self.assertEqual([row.skill_id for row in selected], ["rank1"])
        self.assertEqual(selected[0].admission_mode.value, "AUDIT_FALLBACK")
        cards = prepare_admitted_skill_cards(
            [{"skill_id": "rank1", "procedure": ["inspect shape"]}],
            selected,
            {},
        )
        self.assertEqual(cards[0]["admission_mode"], "AUDIT_FALLBACK")

    def test_retry_contracts_are_structured_and_source_blind(self):
        self.assertTrue(hasattr(contracts, "InvalidAnswerAudit"))
        audit = contracts.InvalidAnswerAudit(
            answer="B",
            option_text="four side pins",
            expression_truth=ClauseTruth.CONTRADICTED,
            reason_code="target_truth_contradicted",
            failed_clauses=[{"clause_id": "B_CL1", "source_span": "four side pins", "truth": "CONTRADICTED"}],
            evidence_observation_ids=["AO1"],
        )

        payload = asdict(audit)

        self.assertNotIn("source", payload)
        self.assertNotIn("gold", payload)
        self.assertNotIn("recommended_answer", payload)

    def test_candidate_prompt_contains_cumulative_audit_and_allowed_answers(self):
        audit_type = getattr(contracts, "InvalidAnswerAudit")
        audit = audit_type(
            "B", "four side pins", ClauseTruth.CONTRADICTED,
            "target_truth_contradicted", [], ["VF1"],
        )

        prompt = prompts.baseline_candidate(
            "Which description is correct?",
            [("A", "two pins"), ("B", "four side pins"), ("E", "none")],
            excluded_answers={"B"},
            invalid_audits=[audit],
        )

        self.assertIn("[Previously Invalid Answers]", prompt)
        self.assertIn("[CCEA Invalidity Audits]", prompt)
        self.assertIn("[Allowed Answers]", prompt)
        self.assertIn('"A"', prompt)
        self.assertNotIn("gold", prompt.lower())

    def test_excluded_baseline_answer_repairs_once_then_accepts_allowed_answer(self):
        payloads = iter([
            {"answer": "B", "observations": [], "claims": []},
            {"answer": "C", "observations": [], "claims": []},
        ])

        class Client:
            def __init__(self):
                self.calls = 0

            def json(self, **kwargs):
                self.calls += 1
                return SimpleNamespace(payload=next(payloads))

        client = Client()
        sample = SimpleNamespace(
            question="Which?",
            options=[("A", "a"), ("B", "b"), ("C", "c"), ("E", "none")],
            image_path="x.png",
        )

        card = request_baseline(
            client,
            sample,
            max_tokens=100,
            excluded_answers={"B"},
            invalid_audits=[],
        )

        self.assertEqual(client.calls, 2)
        self.assertEqual(card.locked_answer, "C")
        self.assertTrue(card.provenance["audit_constraint_repair_used"])

    def test_excluded_baseline_answer_abstains_after_second_violation(self):
        class Client:
            def __init__(self):
                self.calls = 0

            def json(self, **kwargs):
                self.calls += 1
                return SimpleNamespace(payload={"answer": "B", "observations": [], "claims": []})

        client = Client()
        sample = SimpleNamespace(
            question="Which?",
            options=[("A", "a"), ("B", "b"), ("C", "c")],
            image_path="x.png",
        )

        card = request_baseline(
            client,
            sample,
            max_tokens=100,
            excluded_answers={"B"},
            invalid_audits=[],
        )

        self.assertEqual(client.calls, 2)
        self.assertIsNone(card.locked_answer)
        self.assertTrue(card.abstain)
        self.assertIn("excluded_answer_after_repair", card.diagnostics)


class UnifiedEBundleTests(unittest.TestCase):
    @staticmethod
    def clauses():
        return {
            answer: [OptionClause(f"{answer}_CL1", answer, answer, ClauseLogic.ATOMIC, 0, 1)]
            for answer in "ABCD"
        }

    def test_e_full_is_resolved_by_normal_evidence_status(self):
        alignments = {
            answer: {f"{answer}_CL1": {"truth": "CONTRADICTED", "argument_ids": [f"ARG{index}"]}}
            for index, answer in enumerate("ABCD", 1)
        }
        bundles = adjudication.build_answer_bundles(
            {"E"}, self.clauses(), alignments,
            semantics=QuestionSemantics(QueryPolarity.SELECT_TRUE, "default"),
        )

        decision = adjudication.select_by_evidence(bundles, proposed_answers={"E"})

        self.assertEqual(bundles["E"].status, BundleStatus.FULL)
        self.assertEqual(bundles["E"].expression_truth, ClauseTruth.ENTAILED)
        self.assertEqual(decision.final_answer, "E")
        self.assertEqual(decision.status.value, "RESOLVED_BY_EVIDENCE")
        self.assertFalse(hasattr(contracts.DecisionStatus, "RESOLVED_BY_E_GATE"))

    def test_e_is_invalid_not_partial_when_any_ruleout_is_missing(self):
        alignments = {
            answer: {f"{answer}_CL1": {"truth": "CONTRADICTED"}}
            for answer in "ABC"
        }
        alignments["D"] = {"D_CL1": {"truth": "NEI"}}

        bundles = adjudication.build_answer_bundles(
            {"E"}, self.clauses(), alignments,
            semantics=QuestionSemantics(QueryPolarity.SELECT_TRUE, "default"),
        )

        self.assertEqual(bundles["E"].status, BundleStatus.INVALID)
        self.assertNotEqual(bundles["E"].status, BundleStatus.PARTIAL)

    def test_invalid_audit_records_missing_evidence_dimensions(self):
        clauses = {
            "A": [OptionClause("A_CL1", "A", "eight pins", ClauseLogic.ATOMIC, 0, 10)],
        }
        bundles = {
            "A": AnswerBundle(
                "A", BundleStatus.INVALID, expression_truth=ClauseTruth.NEI,
            ),
        }
        primary = PrimaryEvidenceAlignment(
            {}, {}, {"A_CL1": ClauseAlignment("A_CL1", ClauseTruth.NEI, [], [], [])},
        )

        audits = adjudication.build_invalid_answer_audits(
            proposed_answers={"A"}, bundles=bundles, clauses=clauses,
            primary=primary, option_texts={"A": "eight pins"},
            semantics=QuestionSemantics(QueryPolarity.SELECT_TRUE, "default"),
            answer_dimensions={"A": ["pin_count", "pin_layout"]},
        )

        self.assertEqual(
            audits[0].failed_clauses[0]["missing_evidence_dimensions"],
            ["pin_count", "pin_layout"],
        )


class RetryCoordinatorTests(unittest.TestCase):
    def test_retry_audits_exclude_nei_but_keep_contradictions_and_invalid_e(self):
        audits = [
            contracts.InvalidAnswerAudit(
                "A", "a", ClauseTruth.NEI,
                "insufficient_target_evidence", [], [],
            ),
            contracts.InvalidAnswerAudit(
                "B", "b", ClauseTruth.CONTRADICTED,
                "target_truth_contradicted", [], [],
            ),
            contracts.InvalidAnswerAudit(
                "E", "none", ClauseTruth.CONTRADICTED,
                "incomplete_a_to_d_ruleout", [], [],
            ),
        ]

        selected = adjudication.select_retry_audits(audits)

        self.assertEqual([row.answer for row in selected], ["B", "E"])

    def test_select_evaluation_samples_accepts_exact_suffix_ids(self):
        samples = [
            SimpleNamespace(sample_id="task2-example-en-12", split="val", task="task2", question_type="choice"),
            SimpleNamespace(sample_id="task2-example-en-112", split="val", task="task2", question_type="choice"),
        ]

        selected = pipeline.select_evaluation_samples(
            samples, splits=("val",), limit=0, sample_ids=("en-12",),
        )

        self.assertEqual([row.sample_id for row in selected], ["task2-example-en-12"])

    def test_loop_accumulates_invalid_answers_and_stops_after_three_rounds(self):
        self.assertTrue(hasattr(pipeline, "execute_retry_loop"))
        invalid_type = getattr(contracts, "InvalidAnswerAudit")
        outcome_type = getattr(pipeline, "RoundOutcome")
        calls = []

        def run_round(round_index, excluded_answers, invalid_audits, terminal_round):
            calls.append((round_index, set(excluded_answers), terminal_round))
            answer = {1: "A", 2: "B", 3: "C"}[round_index]
            audit = invalid_type(
                answer, answer, ClauseTruth.CONTRADICTED,
                "target_truth_contradicted", [], [f"VF{round_index}"],
            )
            return outcome_type(
                hypotheses={"baseline": SourceHypothesis("baseline", answer)},
                decision=SimpleNamespace(final_answer=answer if terminal_round else ""),
                admission={},
                adjudication={"bundles": {answer: AnswerBundle(answer, BundleStatus.INVALID)}},
                invalid_audits=[audit],
                all_invalid=True,
            )

        outcome, records = pipeline.execute_retry_loop(run_round, max_rounds=3)

        self.assertEqual(calls, [
            (1, set(), False),
            (2, {"A"}, False),
            (3, {"A", "B"}, True),
        ])
        self.assertEqual(outcome.decision.final_answer, "C")
        self.assertEqual(len(records), 3)
        self.assertTrue(records[-1].termination_reason == "loop_exhausted")

    def test_loop_stops_as_soon_as_a_non_invalid_bundle_exists(self):
        outcome_type = getattr(pipeline, "RoundOutcome")
        calls = []

        def run_round(round_index, excluded_answers, invalid_audits, terminal_round):
            calls.append(round_index)
            return outcome_type(
                hypotheses={"raw": SourceHypothesis("raw", "D")},
                decision=SimpleNamespace(final_answer="D"),
                admission={},
                adjudication={"bundles": {"D": AnswerBundle("D", BundleStatus.FULL)}},
                invalid_audits=[],
                all_invalid=False,
            )

        outcome, records = pipeline.execute_retry_loop(run_round, max_rounds=3)

        self.assertEqual(calls, [1])
        self.assertEqual(outcome.decision.final_answer, "D")
        self.assertEqual(records[0].termination_reason, "evidence_available")

    def test_non_eliminable_all_invalid_is_not_reported_as_loop_exhausted(self):
        outcome_type = getattr(pipeline, "RoundOutcome")

        def run_round(round_index, excluded_answers, invalid_audits, terminal_round):
            return outcome_type(
                hypotheses={"baseline": SourceHypothesis("baseline", "B")},
                decision=SimpleNamespace(final_answer="B"),
                admission={},
                adjudication={"bundles": {"B": AnswerBundle("B", BundleStatus.INVALID)}},
                invalid_audits=[],
                all_invalid=True,
            )

        _, records = pipeline.execute_retry_loop(run_round, max_rounds=3)

        self.assertEqual(len(records), 1)
        self.assertEqual(
            records[0].termination_reason,
            "non_eliminable_invalid",
        )

    def test_sample_retry_reexecutes_ea_and_shg_with_cumulative_feedback(self):
        invalid_type = getattr(contracts, "InvalidAnswerAudit")
        sample = SimpleNamespace(
            sample_id="sample-1",
            question="Which?",
            options=[("A", "a"), ("B", "b"), ("C", "c"), ("D", "d"), ("E", "none")],
            image_path="image.png",
            answer="B",
        )
        config = SimpleNamespace(
            token_budgets=SimpleNamespace(candidate=100),
        )
        invalid_audit = invalid_type(
            "A", "a", ClauseTruth.CONTRADICTED,
            "target_truth_contradicted",
            [{
                "source_span": "eight peripheral pins",
                "missing_evidence_dimensions": ["pin_count", "pin_layout"],
            }],
            ["VF1"],
        )
        adjudications = iter([
            (
                SimpleNamespace(final_answer=""),
                {
                    "bundles": {"A": AnswerBundle("A", BundleStatus.INVALID)},
                    "invalid_audits": [invalid_audit],
                    "all_invalid": True,
                },
            ),
            (
                SimpleNamespace(final_answer="B"),
                {
                    "bundles": {"B": AnswerBundle("B", BundleStatus.FULL)},
                    "invalid_audits": [],
                    "all_invalid": False,
                },
            ),
        ])
        baseline_calls = []
        retrieval_feedback = []
        skill_feedback = []

        def baseline(*args, **kwargs):
            baseline_calls.append(set(kwargs["excluded_answers"]))
            answer = "A" if len(baseline_calls) == 1 else "B"
            return SourceHypothesis("baseline", answer)

        def retrieve(*args, **kwargs):
            retrieval_feedback.append(kwargs.get("admission_feedback"))
            return None, None

        def skill_gate(*args, **kwargs):
            skill_feedback.append(kwargs.get("admission_feedback"))
            return (
                [{"skill_id": "s1", "admission_mode": "NORMAL"}],
                [SimpleNamespace(skill_id="s1", admission_mode=AdmissionMode.NORMAL)],
                [], [{"skill_id": "s1"}],
            )

        with (
            patch.object(pipeline, "retrieve_visual_case", side_effect=retrieve) as retrieval,
            patch.object(pipeline, "_raw_gate", return_value=(SimpleNamespace(raw_transfer_used=False), {})) as raw_gate,
            patch.object(pipeline, "_skill_gate", side_effect=skill_gate) as skill_gate_mock,
            patch.object(pipeline, "request_baseline", side_effect=baseline),
            patch.object(pipeline, "request_raw", side_effect=lambda *args, **kwargs: SourceHypothesis("raw", "A" if not kwargs["excluded_answers"] else "B")),
            patch.object(pipeline, "request_skill", side_effect=lambda *args, **kwargs: SourceHypothesis("skill", "A" if not kwargs["excluded_answers"] else "B")),
            patch.object(pipeline, "_run_adjudication", side_effect=lambda *args, **kwargs: next(adjudications)),
        ):
            outcome, records = pipeline.run_sample_with_retry(
                client=object(), sample=sample, train=[], signatures={"sample-1": {}},
                bank={}, config=config, semantic_parser=object(), max_rounds=3,
            )

        self.assertEqual(retrieval.call_count, 2)
        self.assertEqual(raw_gate.call_count, 2)
        self.assertEqual(skill_gate_mock.call_count, 2)
        self.assertEqual(baseline_calls, [set(), {"A"}])
        expected_feedback = {
            "failed_clauses": ["eight peripheral pins"],
            "missing_evidence_dimensions": ["pin_count", "pin_layout"],
        }
        self.assertEqual(retrieval_feedback, [{}, expected_feedback])
        self.assertEqual(skill_feedback, [{}, expected_feedback])
        self.assertEqual(outcome.decision.final_answer, "B")
        self.assertEqual(len(records), 2)

    def test_frozen_first_round_skips_ea_and_shg(self):
        sample = SimpleNamespace(
            sample_id="sample-1", question="Which?",
            options=[("A", "one"), ("B", "two")],
        )
        frozen = {
            "baseline": SourceHypothesis("baseline", "B"),
            "raw": SourceHypothesis("raw", "B"),
            "skill": SourceHypothesis("skill", "A"),
        }
        decision = contracts.CCEADecision(
            contracts.DecisionStatus.RESOLVED_BY_EVIDENCE,
            "B",
            contracts.DecisionStatus.RESOLVED_BY_EVIDENCE,
        )

        with (
            patch.object(
                pipeline, "retrieve_visual_case",
                side_effect=AssertionError("EA must not run for frozen round one"),
            ),
            patch.object(
                pipeline, "_run_adjudication",
                return_value=(decision, {"all_invalid": False, "invalid_audits": []}),
            ),
        ):
            outcome, records = pipeline.run_sample_with_retry(
                client=object(), sample=sample, train=[], signatures={}, bank={},
                config=pipeline.AHAConfig(), semantic_parser=object(),
                initial_hypotheses=frozen,
                initial_admission={"source": "v5-trace"},
            )

        self.assertEqual(outcome.hypotheses, frozen)
        self.assertTrue(outcome.admission["frozen_first_round_hypotheses"])
        self.assertEqual(outcome.admission["source"], "v5-trace")
        self.assertEqual(len(records), 1)


class RetryReportingTests(unittest.TestCase):
    def test_report_tracks_retry_recovery_fallback_and_e_bundles(self):
        decision = contracts.CCEADecision(
            contracts.DecisionStatus.RESOLVED_BY_EVIDENCE,
            "B",
            contracts.DecisionStatus.RESOLVED_BY_EVIDENCE,
        )
        result = contracts.AHAResult(
            sample_id="x",
            gold_answer="B",
            hypotheses={
                "baseline": SourceHypothesis("baseline", "B"),
                "raw": SourceHypothesis("raw", "B"),
                "skill": SourceHypothesis("skill", "B"),
            },
            decision=decision,
            admission={"audit_fallback_used": True},
            adjudication={
                "bundles": {"B": AnswerBundle("B", BundleStatus.FULL)},
                "final_alignment": {"arguments": []},
                "clause_diagnostics": [],
                "diagnostics": {},
                "audit_rounds": [
                    {
                        "round_index": 1,
                        "excluded_answers": [],
                        "hypotheses": {"baseline": {"locked_answer": "A"}},
                        "bundle_statuses": {"A": "INVALID"},
                        "retry_triggered": True,
                        "termination_reason": "retry_required",
                        "admission": {"audit_fallback_used": True},
                    },
                    {
                        "round_index": 2,
                        "excluded_answers": ["A"],
                        "hypotheses": {"baseline": {"locked_answer": "B"}},
                        "bundle_statuses": {"B": "FULL"},
                        "retry_triggered": False,
                        "termination_reason": "evidence_available",
                        "admission": {"audit_fallback_used": False},
                    },
                ],
                "audit_loop": {"round_count": 2, "loop_triggered": True, "loop_exhausted": False},
            },
        )
        e_result = contracts.AHAResult(
            sample_id="e",
            gold_answer="E",
            hypotheses={"baseline": SourceHypothesis("baseline", "E")},
            decision=contracts.CCEADecision(
                contracts.DecisionStatus.RESOLVED_BY_EVIDENCE,
                "E",
                contracts.DecisionStatus.RESOLVED_BY_EVIDENCE,
            ),
            adjudication={
                "bundles": {"E": AnswerBundle("E", BundleStatus.FULL)},
                "final_alignment": {"arguments": []},
                "clause_diagnostics": [],
                "diagnostics": {},
                "audit_rounds": [],
            },
        )

        report = summarize_results([result, e_result])

        self.assertEqual(report["audit_loop_trigger_count"], 1)
        self.assertEqual(report["initial_all_invalid_count"], 1)
        self.assertEqual(report["all_invalid_recovered_count"], 1)
        self.assertEqual(report["masked_answer_recurrence_count"], 0)
        self.assertEqual(report["audit_fallback_sample_count"], 1)
        self.assertEqual(report["audit_round_count_distribution"], {"1": 1, "2": 1})
        self.assertEqual(report["e_proposed_count"], 1)
        self.assertEqual(report["e_full_count"], 1)
        self.assertEqual(report["e_invalid_count"], 0)


if __name__ == "__main__":
    unittest.main()
