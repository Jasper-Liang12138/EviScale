from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from frozen_transport import BASE_MODEL, PROVIDER, REASONING, ROUTED_MODEL, shape_request
from validate_configs import EXPECTED, validate


def test_exact_five_seed_configs_match_the_frozen_protocol() -> None:
    config_dir = ROOT / "configs" / "seeds"
    paths = sorted(config_dir.glob("seed*.yaml"))
    assert {path.name for path in paths} == {
        f"seed{seed}.yaml" for seed in EXPECTED
    }
    for seed in EXPECTED:
        validate(config_dir / f"seed{seed}.yaml", seed)


def test_transport_applies_the_formal_floor_protocol() -> None:
    incoming = {
        "model": BASE_MODEL,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "opaque"}],
        "provider": {"require_parameters": True},
    }
    outgoing = shape_request(incoming)
    assert outgoing["model"] == ROUTED_MODEL
    assert outgoing["reasoning"] == REASONING
    assert outgoing["provider"] == PROVIDER
    assert outgoing["max_tokens"] == 100
    assert outgoing["messages"] == incoming["messages"]
