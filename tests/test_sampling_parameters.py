from dataclasses import fields

from eviscale.config import SamplingConfig, TokenBudgets
from eviscale.vlm_client import StructuredVLMClient


def test_sampling_profiles_are_fixed_per_role():
    expected = {
        "ea_gate": (0.0, 1.0, 13),
        "evidence_fusion": (0.0, 1.0, 13),
        "clause_verifier": (0.0, 1.0, 13),
        "baseline_shg": (0.8, 0.95, 13),
        "raw_shg": (0.8, 0.95, 37),
        "skill_shg": (0.8, 0.95, 71),
        "contrastive": (0.1, 1.0, 13),
        "strict": (0.1, 1.0, 13),
    }

    sampling = SamplingConfig()
    assert set(sampling.__dataclass_fields__) == set(expected)
    for role, values in expected.items():
        parameters = sampling.for_role(role)
        assert (parameters.temperature, parameters.top_p, parameters.seed) == values



def test_sampling_profiles_can_be_overridden_from_yaml_mapping():
    sampling = SamplingConfig.from_mapping({
        "baseline_shg": {"temperature": 0.2, "top_p": 0.9, "seed": 99}
    })

    assert sampling.baseline_shg.temperature == 0.2
    assert sampling.baseline_shg.top_p == 0.9
    assert sampling.baseline_shg.seed == 99
    assert sampling.raw_shg.temperature == 0.8

def test_stage3_token_budgets_use_atomic_evidence_role_names():
    budgets = TokenBudgets()

    assert budgets.baseline_shg == 1000
    assert budgets.raw_shg == 1400
    assert budgets.skill_shg == 1600
    assert budgets.evidence_fusion == 800
    assert budgets.clause_verifier == 1000
    assert budgets.strict == 300
    assert {"evidence_fusion_retry", "clause_verifier_retry", "strict_retry"} <= {
        field.name for field in fields(TokenBudgets)
    }


def test_structured_client_forwards_sampling_parameters_to_transport():
    calls = []

    def request(**kwargs):
        calls.append(kwargs)
        return {"text": '{"ok":true}', "finish_reason": "stop", "usage": {}}

    client = StructuredVLMClient(request)
    client.generate_json(
        prompt="prompt",
        system="system",
        image_paths=(),
        max_tokens=10,
        required_keys={"ok"},
        temperature=0.6,
        top_p=0.95,
        seed=71,
    )

    assert calls[0]["temperature"] == 0.6
    assert calls[0]["top_p"] == 0.95
    assert calls[0]["seed"] == 71
