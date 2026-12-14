import hashlib
import json

import pytest

from eviscale.contracts import AnswerValue, SourceHypothesis
from eviscale.adapters.reference_text_qa import ReferenceTextQAAdapter
from eviscale.config import EviScaleConfig
from eviscale.pipeline import EviScalePipeline
from eviscale.evidence_fusion import (
    apply_evidence_fusion,
    collect_evidence_proposals,
    evidence_fusion_schema,
)
from eviscale.prompting import PromptComposer, SYSTEM_CCEA_FUSION
from eviscale.prompting import CCEAPromptMask


class MinimalAdapter:
    @staticmethod
    def prompt_context(role, query):
        return {"role": role, "answer_schema": "A|B|C|D|E"}


class EmptyStore:
    def list_for(self, query):
        return ()


class Writer:
    def write_trace(self, payload):
        pass

    def write_report(self, payload):
        pass


class FusionClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def generate_json(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response

    def call_stats(self):
        return {"count": len(self.calls)}


def _hypotheses(order=("baseline", "raw", "skill")):
    rows = {
        "baseline": SourceHypothesis(
            "baseline",
            AnswerValue.for_qa("x"),
            observations=[{
                "text": "The component has five visible pins.",
                "dimension": "pin_count",
            }],
        ),
        "raw": SourceHypothesis(
            "raw",
            AnswerValue.for_qa("x"),
            observations=[{
                "text": "Five pins are visible on the component.",
                "dimension": "pin_count",
            }],
        ),
        "skill": SourceHypothesis(
            "skill",
            AnswerValue.for_qa("x"),
            observations=[{
                "text": "The pins are on the left side.",
                "dimension": "pin_location",
            }],
        ),
    }
    return {source: rows[source] for source in order}


def test_proposal_ids_are_stable_and_source_order_independent():
    first = collect_evidence_proposals("sample-1", _hypotheses())
    second = collect_evidence_proposals(
        "sample-1", _hypotheses(("skill", "raw", "baseline"))
    )

    assert [row.proposal_id for row in first] == [row.proposal_id for row in second]
    assert all(row.proposal_id.startswith("evidence_") for row in first)


def test_vlm_group_plan_merges_original_text_and_provenance_only():
    proposals = collect_evidence_proposals("sample-1", _hypotheses())
    pin_rows = [row for row in proposals if row.dimension == "pin_count"]
    payload = {"merge_groups": [{
        "member_ids": [row.proposal_id for row in pin_rows]
    }]}

    result = apply_evidence_fusion("sample-1", proposals, payload)

    assert len(result.evidence) == 2
    merged = next(row for row in result.evidence if len(row.proposed_by) == 2)
    assert merged.text in {row.text for row in pin_rows}
    assert merged.text == max((row.text for row in pin_rows), key=len)
    assert merged.proposed_by == ["baseline", "raw"]
    assert result.diagnostics["fallback_used"] is False
    assert result.diagnostics["merged_proposal_count"] == 2
    assert result.diagnostics["cross_source_group_count"] == 1
    assert result.diagnostics["group_size_distribution"] == {"2": 1}


def test_unmentioned_evidence_remains_singletons_without_amplification():
    proposals = collect_evidence_proposals("sample-1", _hypotheses())

    result = apply_evidence_fusion(
        "sample-1", proposals, {"merge_groups": []}
    )

    assert len(result.evidence) == len(proposals)
    assert {row.text for row in result.evidence} == {row.text for row in proposals}
    assert result.diagnostics["reduction_rate"] == 0.0


def test_equal_length_canonical_text_uses_normalized_text_hash():
    hypotheses = {
        "baseline": SourceHypothesis(
            "baseline",
            AnswerValue.for_qa("x"),
            observations=[{"text": "Visible red pad", "dimension": "color"}],
        ),
        "raw": SourceHypothesis(
            "raw",
            AnswerValue.for_qa("x"),
            observations=[{"text": "Red pad visible", "dimension": "color"}],
        ),
    }
    proposals = collect_evidence_proposals("canonical", hypotheses)
    payload = {"merge_groups": [{
        "member_ids": [row.proposal_id for row in proposals]
    }]}

    result = apply_evidence_fusion("canonical", proposals, payload)

    expected = min(
        (row.text for row in proposals),
        key=lambda text: hashlib.sha256(text.lower().encode()).hexdigest(),
    )
    assert result.evidence[0].text == expected
    assert result.evidence[0].text in {row.text for row in proposals}


@pytest.mark.parametrize(
    "payload",
    [
        {"merge_groups": [{"member_ids": ["missing", "also_missing"]}]},
        {"merge_groups": [{"member_ids": ["placeholder"]}]},
        {"merge_groups": "invalid"},
    ],
)
def test_invalid_plan_falls_back_to_identity(payload):
    proposals = collect_evidence_proposals("sample-1", _hypotheses())
    if payload["merge_groups"] and isinstance(payload["merge_groups"], list):
        ids = [row.proposal_id for row in proposals]
        if payload["merge_groups"][0]["member_ids"] == ["placeholder"]:
            payload = {"merge_groups": [{"member_ids": [ids[0]]}]}

    result = apply_evidence_fusion("sample-1", proposals, payload)

    assert result.diagnostics["fallback_used"] is True
    assert len(result.evidence) == len(proposals)


def test_overlapping_groups_fall_back_as_one_plan():
    proposals = collect_evidence_proposals("sample-1", _hypotheses())
    ids = [row.proposal_id for row in proposals]
    payload = {
        "merge_groups": [
            {"member_ids": [ids[0], ids[1]]},
            {"member_ids": [ids[1], ids[2]]},
        ]
    }

    result = apply_evidence_fusion("sample-1", proposals, payload)

    assert result.diagnostics["fallback_used"] is True
    assert result.fusion_plan == {"merge_groups": []}
    assert len(result.evidence) == 3


def test_schema_only_allows_current_proposal_ids():
    schema = evidence_fusion_schema(["evidence_a", "evidence_b"])
    groups = schema["properties"]["merge_groups"]

    assert groups["items"]["properties"]["member_ids"]["minItems"] == 2
    assert groups["items"]["properties"]["member_ids"]["items"]["enum"] == [
        "evidence_a",
        "evidence_b",
    ]
    assert "uniqueItems" not in groups["items"]["properties"]["member_ids"]


def test_fusion_prompt_contains_only_anonymous_evidence():
    proposals = collect_evidence_proposals("sample-1", _hypotheses())

    system, prompt = PromptComposer(MinimalAdapter()).plan_evidence_fusion(
        proposals
    )
    payload, _ = json.JSONDecoder().raw_decode(prompt)

    assert system == SYSTEM_CCEA_FUSION
    assert set(payload) == {"evidence"}
    assert set(payload["evidence"][0]) == {
        "id", "text", "dimension", "evidence_type"
    }
    assert "baseline" not in prompt
    assert "raw" not in prompt
    assert "skill" not in prompt
    assert "Question" not in prompt
    assert "Options" not in prompt
    assert "answer_schema" not in prompt
    assert "Do not verify" in system
    assert "Omit every uncertain merge" in prompt


def test_fusion_prompt_rejects_related_but_non_equivalent_evidence():
    proposals = collect_evidence_proposals("sample-1", _hypotheses())

    _, prompt = PromptComposer(MinimalAdapter()).plan_evidence_fusion(proposals)

    assert "Most evidence items should remain singletons" in prompt
    assert "same object or image is not equivalence" in prompt
    assert "related, compatible, or mutually supportive is not equivalence" in prompt
    assert "A versus A and B" in prompt
    assert "left versus right" in prompt
    assert "empty merge_groups" in prompt
    assert "at most one group" in prompt


def _pipeline(client):
    return EviScalePipeline(
        adapter=ReferenceTextQAAdapter(),
        client=client,
        experience_store=EmptyStore(),
        skill_store=EmptyStore(),
        artifact_writer=Writer(),
    )


def test_empty_or_single_proposal_skips_fusion_vlm():
    client = FusionClient(error=AssertionError("must not call VLM"))
    pipeline = _pipeline(client)
    query = ReferenceTextQAAdapter().to_problem({
        "sample_id": "one", "question": "text"
    }).to_inference_input()
    hypotheses = {
        "baseline": SourceHypothesis(
            "baseline",
            AnswerValue.for_qa("x"),
            observations=[{"text": "One fact", "dimension": "text"}],
        )
    }

    result = pipeline._fuse_evidence(query, hypotheses)

    assert len(result.evidence) == 1
    assert result.diagnostics["vlm_skipped"] is True
    assert client.calls == []


def test_fusion_vlm_failure_returns_identity_without_stopping_sample():
    client = FusionClient(error=RuntimeError("provider unavailable"))
    pipeline = _pipeline(client)
    query = ReferenceTextQAAdapter().to_problem({
        "sample_id": "failure", "question": "text"
    }).to_inference_input()

    result = pipeline._fuse_evidence(query, _hypotheses())

    assert len(result.evidence) == 3
    assert result.diagnostics["fallback_used"] is True
    assert result.diagnostics["fallback_reason"] == "RuntimeError:provider unavailable"
    assert len(client.calls) == 1
    assert client.calls[0]["image_paths"] == ()
    assert client.calls[0]["repair_prompt"] is not None
    assert client.calls[0]["retry_max_tokens"] == 2400


def test_v6_defaults_to_blinded_ccea_ids():
    assert EviScaleConfig().blind_ccea_ids is True


def test_prompt_mask_can_preserve_canonical_ids_and_option_order():
    adapter = ReferenceTextQAAdapter()
    query = adapter.to_problem({
        "sample_id": "identity-mask", "question": "text"
    }).to_inference_input()
    mask = CCEAPromptMask.create(query, {"candidate"}, {}, opaque=False)

    assert mask.encode_candidate("candidate") == "candidate"
    assert mask.option_order == ()
