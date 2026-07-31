from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from eviscale_repro.common.client import Generation
from eviscale_repro.common.data import Sample
from eviscale_repro.methods import get_method
from eviscale_repro.methods.base import MethodResult


@dataclass
class ScriptedClient:
    responses: list[str]
    model: str = "test/model"

    def __post_init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> Generation:
        self.calls.append(dict(kwargs))
        if not self.responses:
            raise AssertionError("adapter made more calls than the frozen contract")
        return Generation(
            text=self.responses.pop(0),
            usage={
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "cost": 0.001,
            },
            provider="test",
            model="test/model",
            request_id=f"request-{len(self.calls)}",
            finish_reason="stop",
        )


@pytest.fixture
def sample() -> Sample:
    return Sample(
        sample_id="sample-1",
        question="Which component is highlighted?",
        options=("A component", "B component", "C component", "D component"),
        answer="B",
        image_path=Path("synthetic.png"),
        split="synthetic",
    )


def test_direct_uses_five_independent_samples(sample: Sample) -> None:
    client = ScriptedClient(["The answer is B."] * 5)

    result = get_method("direct").run(sample, client, seed=213)

    assert result.prediction == "B"
    assert len(client.calls) == 5
    assert {call["temperature"] for call in client.calls} == {0.7}
    assert {call["top_p"] for call in client.calls} == {None}
    assert {call["max_tokens"] for call in client.calls} == {None}
    assert len({call["seed"] for call in client.calls}) == 5


def test_self_consistency_uses_five_reasoning_paths(sample: Sample) -> None:
    client = ScriptedClient(["Reasoning. The answer is B."] * 5)

    result = get_method("self_consistency").run(sample, client, seed=313)

    assert result.prediction == "B"
    assert len(client.calls) == 5
    assert {call["temperature"] for call in client.calls} == {0.7}
    assert all("step by step" in call["messages"][0]["content"] for call in client.calls)


def test_multi_agent_debate_uses_three_agents_two_rounds_five_trials(
    sample: Sample,
) -> None:
    responses = []
    for _ in range(5):
        responses.extend(["Initial analysis."] * 3)
        responses.extend(["Updated analysis. (B)"] * 3)
    client = ScriptedClient(responses)

    result = get_method("multi_agent_debate").run(sample, client, seed=413)

    assert result.prediction == "B"
    assert len(client.calls) == 30
    assert {call["temperature"] for call in client.calls} == {0.7}
    assert {call["max_tokens"] for call in client.calls} == {None}
    assert client.calls[-1]["stage"] == "trial_5_round_2_agent_3"


def test_ranked_voting_uses_eight_seeded_ballots_and_mrrv(
    sample: Sample,
) -> None:
    ballots = [
        '{"ranking":["B","A","C","D"]}',
        '{"ranking":["B","C","A","D"]}',
        '{"ranking":["A","B","C","D"]}',
        '{"ranking":["B","A","D","C"]}',
        '{"ranking":["C","B","A","D"]}',
        '{"ranking":["B","D","A","C"]}',
        '{"ranking":["A","B","D","C"]}',
        '{"ranking":["B","A","C","D"]}',
    ]
    client = ScriptedClient(ballots)

    result = get_method("ranked_voting_sc").run(sample, client, seed=213)

    assert result.prediction == "B"
    assert result.parse_ok
    assert len(client.calls) == 8
    assert [call["seed"] for call in client.calls] == list(range(213, 221))
    assert {call["temperature"] for call in client.calls} == {0.7}
    assert {call["top_p"] for call in client.calls} == {0.9}
    assert {call["max_tokens"] for call in client.calls} == {256}
    assert result.details["primary"] == "mrrv"


def test_debate_or_vote_uses_five_agents_and_five_revision_rounds(
    sample: Sample,
) -> None:
    client = ScriptedClient(
        [
            '{"answer":"B","rationale":"visible evidence"}'
            for _ in range(5 * 6)
        ]
    )

    result = get_method("debate_or_vote").run(sample, client, seed=313)

    assert result.prediction == "B"
    assert len(client.calls) == 30
    assert [call["seed"] for call in client.calls] == list(range(313, 343))
    assert [call["stage"] for call in client.calls[:5]] == [
        "initial_agent_1",
        "initial_agent_2",
        "initial_agent_3",
        "initial_agent_4",
        "initial_agent_5",
    ]
    assert client.calls[-1]["stage"] == "debate_round_5_agent_5"
    assert {call["temperature"] for call in client.calls} == {1.0}
    assert result.details["primary"] == "debate"


def test_self_refine_uses_two_feedback_and_refinement_cycles(
    sample: Sample,
) -> None:
    client = ScriptedClient(
        [
            "Initial visual analysis. ANSWER: A",
            "The option mapping should be checked more carefully.",
            "Revised visual analysis. ANSWER: B",
            "Verify the highlighted boundary against the option text.",
            "Final grounded analysis. ANSWER: B",
        ]
    )

    result = get_method("self_refine").run(sample, client, seed=413)

    assert result.prediction == "B"
    assert [call["stage"] for call in client.calls] == [
        "initial",
        "feedback_1",
        "refine_1",
        "feedback_2",
        "refine_2",
    ]
    assert [call["temperature"] for call in client.calls] == [
        0.4,
        0.3,
        0.2,
        0.3,
        0.2,
    ]
    assert [call["max_tokens"] for call in client.calls] == [
        600,
        700,
        700,
        700,
        700,
    ]


def test_graph_of_thoughts_uses_three_candidates_three_scores_and_aggregation(
    sample: Sample,
) -> None:
    client = ScriptedClient(
        [
            '{"answer":"A","visual_evidence":["a"],"reasoning":"r","eliminated_options":["B"],"confidence":0.7}',
            '{"answer":"B","visual_evidence":["b"],"reasoning":"r","eliminated_options":["A"],"confidence":0.8}',
            '{"answer":"B","visual_evidence":["c"],"reasoning":"r","eliminated_options":["A"],"confidence":0.9}',
            '{"score":40,"supported_answer":"A","visual_support":"a","contradictions":[],"reason":"r"}',
            '{"score":90,"supported_answer":"B","visual_support":"b","contradictions":[],"reason":"r"}',
            '{"score":80,"supported_answer":"B","visual_support":"c","contradictions":[],"reason":"r"}',
            '{"answer":"B","selected_candidate_ids":["candidate_2","candidate_3"],"visual_evidence":["b"],"reasoning":"r"}',
        ]
    )

    result = get_method("graph_of_thoughts").run(sample, client, seed=613)

    assert result.prediction == "B"
    assert [call["stage"] for call in client.calls] == [
        "candidate_1",
        "candidate_2",
        "candidate_3",
        "score_candidate_1",
        "score_candidate_2",
        "score_candidate_3",
        "aggregate",
    ]
    assert len(client.calls) == 7
    assert {call["temperature"] for call in client.calls} == {0.0}
    assert [call["max_tokens"] for call in client.calls] == [
        1200,
        1200,
        1200,
        1000,
        1000,
        1000,
        1200,
    ]


def test_eviscale_delegates_to_the_frozen_core_backend(sample: Sample) -> None:
    calls: list[tuple[str, int]] = []

    def backend(
        backend_sample: Sample,
        _client: ScriptedClient,
        seed: int,
    ) -> MethodResult:
        calls.append((backend_sample.sample_id, seed))
        return MethodResult(
            prediction="B",
            parse_ok=True,
            calls=(),
            details={"backend": "frozen_eviscale_core_v6"},
        )

    client = ScriptedClient([])
    result = get_method("eviscale", eviscale_backend=backend).run(
        sample,
        client,
        seed=713,
    )

    assert result.prediction == "B"
    assert calls == [("sample-1", 713)]
    assert result.details["backend"] == "frozen_eviscale_core_v6"


def test_unknown_method_is_rejected() -> None:
    with pytest.raises(KeyError, match="unknown method"):
        get_method("not_a_method")
