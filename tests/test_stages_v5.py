import unittest

from eviscale.contracts import (
    AdmittedExperience,
    AnswerMode,
    AnswerOption,
    AnswerValue,
    BundleStatus,
    ClauseLogic,
    ClauseTruth,
    DecisionStatus,
    ExperienceRecord,
    InferenceInput,
    Modality,
    OptionClause,
    TaskCapabilities,
    TransferCriterion,
)
from eviscale.stages.evidence_adjudication import (
    build_answer_bundles,
    parse_clause_verdicts,
    select_by_evidence,
)
from eviscale.stages.experience_admission import run_experience_admission
from eviscale.stages.hypothesis_generation import run_source_separated_generation


def query() -> InferenceInput:
    return InferenceInput(
        sample_id="sample",
        task="demo",
        question="Choose one",
        capabilities=TaskCapabilities(
            modalities=(Modality.TEXT,),
            answer_mode=AnswerMode.MULTIPLE_CHOICE,
        ),
        options=(AnswerOption("left", "Left"), AnswerOption("right", "Right")),
    )


class AdmissionTests(unittest.TestCase):
    def test_rejected_skill_material_is_not_exposed(self):
        current = query()
        experience = ExperienceRecord(
            "experience", current, AnswerValue.for_option(current.options[0])
        )

        class Policy:
            def admit(self, query, experiences):
                return [
                    AdmittedExperience(
                        experiences[0],
                        (TransferCriterion("text", 1.0),),
                        1.0,
                    )
                ]

            def admit_skills(self, query, skills):
                return {
                    "admitted": [skills[0]],
                    "audits": {"rejected_count": 1},
                    "diagnostics": {},
                }

        result = run_experience_admission(
            current,
            policy=Policy(),
            raw_experiences=[experience],
            skill_records=[{"skill_id": "kept"}, {"skill_id": "rejected"}],
        )
        self.assertEqual([row["skill_id"] for row in result.admitted_skills], ["kept"])
        self.assertFalse(hasattr(result, "rejected_skills"))


class HypothesisTests(unittest.TestCase):
    def test_answers_are_typed_and_sources_are_separate(self):
        current = query()

        def parse_answer(payload, inference_input):
            option = next(
                row for row in inference_input.options
                if row.option_id == payload["answer"]
            )
            return AnswerValue.for_option(option)

        cards = run_source_separated_generation(
            current,
            payloads={
                "baseline": {"answer": "left", "observations": ["one"]},
                "raw": {"answer": "right", "observations": ["two"]},
                "skill": {"answer": "left", "observations": ["three"]},
            },
            parse_answer=parse_answer,
        )
        self.assertEqual(cards["raw"].locked_answer.answer_id, "right")
        self.assertNotIn("answer", cards["raw"].to_dict())
        self.assertEqual(set(cards), {"baseline", "raw", "skill"})


class AdjudicationTests(unittest.TestCase):
    def test_arbitrary_candidate_ids_flow_through_clause_verdicts(self):
        clauses = {
            "candidate-alpha": [
                OptionClause(
                    "alpha-clause",
                    "candidate-alpha",
                    "visible mark",
                    ClauseLogic.AND_REQUIRED,
                )
            ]
        }
        verdicts = parse_clause_verdicts(
            {
                "results": [{
                    "clause_id": "alpha-clause",
                    "truth": "ENTAILED",
                    "evidence_ids": ["AE1"],
                }]
            },
            clauses=clauses,
            evidence_ids={"AE1"},
        )
        bundles = build_answer_bundles({"candidate-alpha"}, clauses, verdicts)
        decision = select_by_evidence(
            bundles, proposed_answers={"candidate-alpha"}
        )
        self.assertEqual(verdicts["alpha-clause"].truth, ClauseTruth.ENTAILED)
        self.assertEqual(bundles["candidate-alpha"].status, BundleStatus.FULL)
        self.assertEqual(decision.final_answer, "candidate-alpha")

    def test_special_rule_is_generic_and_explicit(self):
        bundles = {
            "ordinary": {"status": "INVALID"},
            "none-of-these": {"status": "FULL"},
        }
        decision = select_by_evidence(
            bundles,
            proposed_answers=set(bundles),
            special_candidate_ids={"none-of-these"},
        )
        self.assertEqual(decision.status, DecisionStatus.RESOLVED_BY_SPECIAL_RULE)
        self.assertEqual(decision.final_answer, "none-of-these")


if __name__ == "__main__":
    unittest.main()
