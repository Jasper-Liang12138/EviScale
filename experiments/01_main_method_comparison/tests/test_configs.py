from __future__ import annotations

from pathlib import Path

from eviscale_repro.common.config import load_release_config


ROOT = Path(__file__).resolve().parents[1]


def test_release_config_freezes_public_models_methods_and_seeds() -> None:
    config = load_release_config(ROOT)

    assert config.model_ids == (
        "qwen/qwen3-vl-30b-a3b-instruct",
        "qwen/qwen3-vl-8b-instruct",
        "openai/gpt-5-nano",
        "google/gemini-2.5-flash-lite",
    )
    assert config.method_ids == (
        "direct",
        "graph_of_thoughts",
        "self_refine",
        "self_consistency",
        "ranked_voting_sc",
        "debate_or_vote",
        "multi_agent_debate",
        "eviscale",
    )
    assert config.seeds == (213, 313, 413, 613, 713)
    assert config.eval_limit == 100
    assert config.schema_version == 1


def test_release_config_has_no_credentials_or_machine_paths() -> None:
    config_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((ROOT / "configs").glob("*.yaml"))
    )

    assert "sk-or-v1-" not in config_text
    assert "/work" + "/home/" not in config_text
    assert "/Users" + "/" not in config_text
    assert "OPENROUTER_API_KEY:" not in config_text
