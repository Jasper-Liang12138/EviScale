import json
import threading
import time

import pytest

from eviscale.adapters.task2 import Task2Adapter
from eviscale.config import EviScaleConfig, ConcurrencyConfig
from eviscale.contracts import (
    AdmissionResult,
    AnswerMode,
    AnswerOption,
    AnswerValue,
    EvidenceConfidence,
    GroundedEvidence,
    GroundingRef,
    InferenceInput,
    MediaAsset,
    Modality,
    SourceEvidenceBundle,
    SourceHypothesis,
    TaskCapabilities,
)
from eviscale.grounded_evidence import parse_source_evidence
from eviscale.pipeline import EviScalePipeline
from eviscale.prompting import PromptComposer
from eviscale.stages.experience_admission import run_experience_admission


def query():
    return InferenceInput(
        sample_id="s1",
        task="task2",
        question="Which package is shown?",
        capabilities=TaskCapabilities(
            modalities=(Modality.TEXT, Modality.IMAGE),
            answer_mode=AnswerMode.MULTIPLE_CHOICE,
        ),
        media_assets=(MediaAsset("image", Modality.IMAGE, "current.png"),),
        options=(AnswerOption("A", "SOIC"), AnswerOption("B", "DIP")),
    )


def response_payload(evidence_type="VISUAL_FACT"):
    return {
        "answer": "A",
        "evidence": [{
            "local_id": "E1",
            "evidence_type": evidence_type,
            "content": "Eight leads are visible around the package.",
            "dimension": "pin_count",
            "groundings": [{
                "asset_id": "current:image",
                "region_description": "package boundary",
                "bbox_norm": [0.1, 0.2, 0.8, 0.9],
            }],
            "transfer_condition": "",
            "transfer_limit": "",
            "skill_id": "",
            "applicability": "",
            "failure_boundary": "",
        }],
    }


def test_single_call_prompt_contains_options_and_only_answer_plus_evidence_contract():
    composer = PromptComposer(Task2Adapter())
    system, prompt, _ = composer.source_grounded_hypothesis(
        "baseline",
        query(),
        assets=[{"asset_id": "current:image", "role": "CURRENT", "modality": "image"}],
        input_token_limit=3000,
    )
    payload = json.loads(prompt.splitlines()[0])

    assert payload["query"]["options"][0]["content"] == "SOIC"
    assert "claims" not in prompt.lower().split("return answer plus", 1)[0]
    assert "every returned evidence item must materially support" in system.lower()
    assert "answer" in prompt
    assert "evidence" in prompt


def test_grounded_evidence_has_stable_program_id_and_preserves_local_id():
    first = parse_source_evidence(
        sample_id="s1",
        source="baseline",
        payload=response_payload(),
        allowed_asset_ids=["current:image"],
        current_asset_ids=["current:image"],
    )
    second = parse_source_evidence(
        sample_id="s1",
        source="baseline",
        payload=response_payload(),
        allowed_asset_ids=["current:image"],
        current_asset_ids=["current:image"],
    )

    assert first.digest == second.digest
    assert first.evidence[0].evidence_id == second.evidence[0].evidence_id
    assert first.evidence[0].metadata["local_id"] == "E1"
    assert first.diagnostics["all_evidence_supports_answer"]


def test_invalid_answer_directed_or_ungrounded_evidence_is_rejected():
    payload = response_payload()
    payload["evidence"][0]["content"] = "The correct answer is SOIC."
    bundle = parse_source_evidence(
        sample_id="s1",
        source="baseline",
        payload=payload,
        allowed_asset_ids=["current:image"],
        current_asset_ids=["current:image"],
    )
    assert bundle.evidence == []
    assert bundle.diagnostics["rejected"]


def test_raw_and_skill_relation_evidence_require_current_grounding_and_conditions():
    raw_payload = response_payload("RAW_TRANSFER")
    raw_payload["evidence"][0]["transfer_condition"] = "The current package outline matches."
    raw_payload["evidence"][0]["transfer_limit"] = "Supports family, not exact model."
    raw_bundle = parse_source_evidence(
        sample_id="s1",
        source="raw",
        payload=raw_payload,
        allowed_asset_ids=["current:image"],
        current_asset_ids=["current:image"],
    )
    assert raw_bundle.evidence[0].evidence_type == "RAW_TRANSFER"

    skill_payload = response_payload("SKILL_APPLICATION")
    skill_payload["evidence"][0].update({
        "skill_id": "S1",
        "applicability": "APPLICABLE",
        "failure_boundary": "No boundary is triggered.",
    })
    skill_bundle = parse_source_evidence(
        sample_id="s1",
        source="skill",
        payload=skill_payload,
        allowed_asset_ids=["current:image"],
        current_asset_ids=["current:image"],
    )
    assert skill_bundle.evidence[0].metadata["skill_id"] == "S1"


class EmptyStore:
    def list_for(self, query):
        return ()


class Writer:
    def write_trace(self, payload):
        pass

    def write_report(self, payload):
        pass


class Client:
    def generate_json(self, **kwargs):
        raise AssertionError("patched source method must avoid client calls")

    def call_stats(self):
        return {}


def test_shg_uses_one_parallel_source_grounded_wave_with_barrier():
    pipeline = EviScalePipeline(
        adapter=Task2Adapter(),
        client=Client(),
        experience_store=EmptyStore(),
        skill_store=EmptyStore(),
        artifact_writer=Writer(),
        config=EviScaleConfig(concurrency=ConcurrencyConfig(shg_workers=3)),
    )
    events = []
    lock = threading.Lock()

    def source_grounded(source, query_value, admission, **kwargs):
        with lock:
            events.append(("start", source, time.perf_counter()))
        time.sleep(0.04)
        item = GroundedEvidence(
            f"GE_{source}",
            "Eight pins are visible.",
            "pin_count",
            [GroundingRef("current:image", "component", None)],
            "package",
            EvidenceConfidence.HIGH,
            True,
        )
        bundle = SourceEvidenceBundle(source, [item], digest=source)
        card = SourceHypothesis(
            source,
            AnswerValue.for_option(query_value.options[0]),
            evidence_ids=[item.evidence_id],
            evidence_bundle=bundle,
        )
        with lock:
            events.append(("end", source, time.perf_counter()))
        return card

    pipeline._source_grounded_for_source = source_grounded
    hypotheses = pipeline._generate_hypotheses(
        query(), AdmissionResult(admitted_skills=[{"skill_id": "S1"}])
    )

    starts = [row[2] for row in events if row[0] == "start"]
    assert max(starts) - min(starts) < 0.03
    assert list(hypotheses) == ["baseline", "raw", "skill"]
    assert pipeline._last_shg_diagnostics["single_call_wave"]["barrier_reached"]
    assert pipeline._last_shg_diagnostics["ccea_started_after_shg_barrier"]


def test_shg_source_failure_propagates_to_evaluation_runner():
    pipeline = EviScalePipeline(
        adapter=Task2Adapter(),
        client=Client(),
        experience_store=EmptyStore(),
        skill_store=EmptyStore(),
        artifact_writer=Writer(),
        config=EviScaleConfig(concurrency=ConcurrencyConfig(shg_workers=3)),
    )

    def source_grounded(source, query_value, admission, **kwargs):
        if source == "raw":
            raise RuntimeError("raw provider failure")
        item = GroundedEvidence(
            f"GE_{source}",
            "Eight pins are visible.",
            "pin_count",
            [GroundingRef("current:image", "component", None)],
            "package",
            EvidenceConfidence.HIGH,
            True,
        )
        return SourceHypothesis(
            source,
            AnswerValue.for_option(query_value.options[0]),
            evidence_ids=[item.evidence_id],
            evidence_bundle=SourceEvidenceBundle(source, [item], digest=source),
        )

    pipeline._source_grounded_for_source = source_grounded

    with pytest.raises(RuntimeError, match="raw provider failure"):
        pipeline._generate_hypotheses(query(), AdmissionResult())


def test_ea_raw_and_skill_branches_run_concurrently_and_join():
    events = []
    lock = threading.Lock()

    class Policy:
        def admit(self, query, experiences):
            return ()

        def admit_raw(self, query, experiences):
            with lock:
                events.append(("raw_start", time.perf_counter()))
            time.sleep(0.05)
            return {"admitted": [], "audits": {}, "diagnostics": {}}

        def admit_skills(self, query, skills):
            with lock:
                events.append(("skill_start", time.perf_counter()))
            time.sleep(0.05)
            return {"admitted": [], "audits": {}, "diagnostics": {}}

    result = run_experience_admission(query(), policy=Policy(), max_workers=4)
    starts = [row[1] for row in events]
    assert max(starts) - min(starts) < 0.03
    assert result.diagnostics["parallel_execution"]["barrier_reached"]
