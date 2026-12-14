import json

from eviscale.adapters.task2.admission import Task2AdmissionPolicy
from eviscale.config import EviScaleConfig
from eviscale.contracts import (
    AdmittedExperience, AdmissionResult, AnswerMode, AnswerOption, AnswerValue,
    ExperienceRecord, InferenceInput, MediaAsset, Modality, TaskCapabilities,
    TransferCriterion,
)
from eviscale.pipeline import EviScalePipeline
from eviscale.stages.experience_admission import run_experience_admission


def current_query():
    return InferenceInput(
        sample_id="current", task="task2", question="Which package?",
        capabilities=TaskCapabilities(
            modalities=(Modality.TEXT, Modality.IMAGE),
            answer_mode=AnswerMode.MULTIPLE_CHOICE,
        ),
        media_assets=(MediaAsset("current", Modality.IMAGE, "current.png"),),
        options=(
            AnswerOption("A", "SOIC"), AnswerOption("B", "DIP"),
            AnswerOption("C", "TO-92"), AnswerOption("D", "SOT-23"),
            AnswerOption("E", "None"),
        ),
        metadata={"visual_signature": {"pin_count": "8"}},
    )


def admitted(sample_id, score):
    current = current_query()
    historical = InferenceInput(
        sample_id=sample_id, task="task2", question=f"Historical {sample_id}",
        capabilities=current.capabilities,
        media_assets=(MediaAsset(sample_id, Modality.IMAGE, f"{sample_id}.png"),),
        options=current.options,
        metadata={"visual_signature": {"pin_count": "8"}},
    )
    record = ExperienceRecord(sample_id, historical, AnswerValue.for_option(current.options[0]))
    return AdmittedExperience(
        record,
        (TransferCriterion("retrieval", score),),
        score,
    )


class AuditClient:
    def __init__(self, rows):
        self.rows = dict(rows)
        self.calls = []

    def generate_json(self, **kwargs):
        self.calls.append(kwargs)
        payload = json.loads(kwargs["prompt"].splitlines()[1])
        sample_id = payload["historical_case"]["sample_id"]
        return self.rows[sample_id]


def audit(intent="yes", visual="yes", options="yes", decision="use"):
    return {
        "same_question_intent": intent,
        "same_visual_pattern": visual,
        "same_option_semantics": options,
        "transfer_decision": decision,
        "reason": "test",
    }


def policy_with_ranked(rows, audits):
    policy = Task2AdmissionPolicy()
    policy.admit = lambda query, experiences: rows
    client = AuditClient({
        row.experience.problem.sample_id: audit_row
        for row, audit_row in zip(rows, audits)
    })
    policy.bind_runtime(client, EviScaleConfig())
    return policy, client


def test_only_top_three_retrieved_cases_are_audited():
    rows = [admitted(f"h{i}", 1 - i / 10) for i in range(4)]
    policy, client = policy_with_ranked(rows, [audit()] * 3)
    result = policy.admit_raw(current_query(), [])
    assert len(client.calls) == 3
    assert result["diagnostics"]["retrieved_count"] == 3
    assert [row["sample_id"] for row in result["audits"]["candidates"]] == ["h0", "h1", "h2"]


def test_candidate_with_most_yes_is_selected():
    rows = [admitted("two-yes", .9), admitted("three-yes", .8), admitted("one-yes", .7)]
    policy, _ = policy_with_ranked(rows, [
        audit(options="partial"),
        audit(),
        audit(visual="partial", options="partial"),
    ])
    result = policy.admit_raw(current_query(), [])
    assert result["diagnostics"]["selected_sample_id"] == "three-yes"
    assert result["admitted"][0].experience.problem.sample_id == "three-yes"


def test_use_with_any_no_is_ineligible():
    rows = [admitted("has-no", .99), admitted("clean", .5)]
    policy, _ = policy_with_ranked(rows, [
        audit(options="no"),
        audit(intent="partial", visual="partial", options="partial"),
    ])
    result = policy.admit_raw(current_query(), [])
    assert result["diagnostics"]["selected_sample_id"] == "clean"
    first = result["audits"]["candidates"][0]
    assert first["yes_count"] == 2
    assert first["no_count"] == 1
    assert not first["eligible"]


def test_fallback_is_ineligible_even_when_all_matches_are_yes():
    rows = [admitted("fallback", .99), admitted("strict", .5)]
    policy, _ = policy_with_ranked(rows, [audit(decision="fallback"), audit(intent="partial")])
    result = policy.admit_raw(current_query(), [])
    assert result["diagnostics"]["selected_sample_id"] == "strict"


def test_equal_audits_use_raw_retrieval_score():
    rows = [admitted("lower", .6), admitted("higher", .8)]
    policy, _ = policy_with_ranked(rows, [audit(intent="partial"), audit(intent="partial")])
    result = policy.admit_raw(current_query(), [])
    assert result["diagnostics"]["selected_sample_id"] == "higher"


def test_all_fallbacks_produce_audited_current_only_result():
    rows = [admitted("h1", .9), admitted("h2", .8), admitted("h3", .7)]
    policy, _ = policy_with_ranked(rows, [
        audit(decision="fallback"), audit(options="no"), audit(decision="fallback"),
    ])
    result = policy.admit_raw(current_query(), [])
    assert result["admitted"] == []
    assert result["diagnostics"]["raw_mode"] == "CURRENT_ONLY"
    assert result["diagnostics"]["eligible_count"] == 0
    assert len(result["audits"]["candidates"]) == 3


def test_stage_preserves_raw_audits_when_no_case_is_admitted():
    class Policy:
        def admit(self, query, experiences):
            return ()

        def admit_raw(self, query, experiences):
            return {
                "admitted": [],
                "audits": {"candidates": [{"sample_id": "h1"}]},
                "diagnostics": {"raw_mode": "CURRENT_ONLY"},
            }

    result = run_experience_admission(current_query(), policy=Policy())
    assert result.raw_experiences == []
    assert result.audits["raw"]["candidates"][0]["sample_id"] == "h1"
    assert result.diagnostics["raw"]["raw_mode"] == "CURRENT_ONLY"


class EmptyStore:
    def list_for(self, query):
        return ()


class Writer:
    def write_trace(self, payload):
        pass

    def write_report(self, payload):
        pass


class CandidateClient:
    def __init__(self):
        self.calls = []

    def generate_json(self, **kwargs):
        self.calls.append(kwargs)
        payload = json.loads(kwargs["prompt"].splitlines()[0])
        asset_id = payload["image_sequence"][0]["asset_id"]
        return {
            "answer": "A",
            "evidence": [{
                "local_id": "E1",
                "evidence_type": "VISUAL_FACT",
                "content": "Eight pins are visible.",
                "dimension": "pin_count",
                "groundings": [{
                    "asset_id": asset_id,
                    "region_description": "component pins",
                    "bbox_norm": None,
                }],
                "transfer_condition": "",
                "transfer_limit": "",
                "skill_id": "",
                "applicability": "",
                "failure_boundary": "",
            }],
        }

    def call_stats(self):
        return {}


def test_current_only_raw_shg_receives_no_historical_media_or_payload():
    client = CandidateClient()
    pipeline = EviScalePipeline(
        adapter=__import__("eviscale.adapters.task2", fromlist=["Task2Adapter"]).Task2Adapter(),
        client=client,
        experience_store=EmptyStore(), skill_store=EmptyStore(), artifact_writer=Writer(),
    )
    admission = AdmissionResult(
        raw_experiences=[],
        diagnostics={"raw": {"raw_mode": "CURRENT_ONLY"}},
    )
    hypotheses = pipeline._generate_hypotheses(current_query(), admission)
    assert len(client.calls) == 2
    raw_call = next(
        call for call in client.calls
        if "Separate current and historical assets" in call["system"]
    )
    assert raw_call["image_paths"] == ("current.png",)
    prompt_payload = json.loads(raw_call["prompt"].splitlines()[0])
    assert prompt_payload["admitted_raw"] == []
    assert hypotheses["raw"].provenance["raw_mode"] == "CURRENT_ONLY"
    assert hypotheses["raw"].provenance["single_call_shg"] is True
    assert hypotheses["raw"].locked_answer.answer_id == "A"
