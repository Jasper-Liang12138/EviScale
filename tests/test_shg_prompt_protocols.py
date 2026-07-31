import json

from eviscale.adapters.reference_text_qa import ReferenceTextQAAdapter
from eviscale.prompting import PromptComposer


def _query():
    return ReferenceTextQAAdapter().to_problem({
        "sample_id": "shg-protocols",
        "question": "Which description is correct?",
        "gold_answer": "blue",
    }).to_inference_input()


def _prompt(source, **kwargs):
    system, prompt = PromptComposer(ReferenceTextQAAdapter()).hypothesis(
        source, _query(), **kwargs
    )
    payload, _ = json.JSONDecoder().raw_decode(prompt)
    return system, prompt, payload


def test_all_sources_share_envelope_but_have_distinct_protocols():
    baseline_system, baseline_prompt, baseline_payload = _prompt("baseline")
    raw_system, raw_prompt, raw_payload = _prompt(
        "raw", admitted_raw=[{"experience_id": "historic-1"}]
    )
    skill_system, skill_prompt, skill_payload = _prompt(
        "skill", admitted_skills=[{"skill_id": "skill-1"}]
    )

    assert set(baseline_payload) == set(raw_payload) == set(skill_payload)
    assert baseline_payload["admitted_raw"] == []
    assert baseline_payload["admitted_skills"] == []
    assert raw_payload["admitted_raw"]
    assert raw_payload["admitted_skills"] == []
    assert skill_payload["admitted_skills"]
    assert skill_payload["admitted_raw"] == []
    assert len({baseline_system, raw_system, skill_system}) == 3
    assert "Inspect the current input independently and answer directly" in baseline_system
    assert "CURRENT INPUT" in raw_system
    assert "HISTORICAL EXPERIENCE" in raw_system
    assert "Skill procedures" in skill_system
    assert "failure boundaries" in skill_system
    assert len({baseline_prompt, raw_prompt, skill_prompt}) == 3
    assert "Check the necessary conditions" not in baseline_prompt
    assert "Search for current-image counterevidence" not in baseline_prompt
    assert "1." not in baseline_prompt
    assert len(baseline_prompt) < len(raw_prompt) < len(skill_prompt)


def test_protocols_forbid_cross_source_evidence_and_answer_shortcuts():
    baseline_system, baseline_prompt, _ = _prompt("baseline")
    raw_system, raw_prompt, _ = _prompt(
        "raw", admitted_raw=[{"experience_id": "historic-1"}]
    )
    skill_system, skill_prompt, _ = _prompt(
        "skill", admitted_skills=[{"skill_id": "skill-1"}]
    )
    combined = "\n".join((baseline_system, baseline_prompt, raw_system, raw_prompt, skill_system, skill_prompt)).lower()

    assert "gold_answer" not in combined
    assert "historical accuracy" not in combined
    assert "source agreement" in combined
    assert "historical answers are never answer keys" in combined
    assert "skills are procedures, not current evidence" in combined


def test_audit_feedback_keeps_source_specific_protocol():
    feedback = {
        "failed_clauses": ["the necessary visible property"],
        "missing_evidence_dimensions": ["pin_layout"],
    }
    baseline_system, baseline_prompt, _ = _prompt(
        "baseline", audit_feedback=feedback
    )
    raw_system, raw_prompt, _ = _prompt("raw", audit_feedback=feedback)
    skill_system, skill_prompt, _ = _prompt("skill", audit_feedback=feedback)

    assert "re-check the current input directly" in baseline_prompt.lower()
    assert "re-test transfer on the current input" in raw_prompt.lower()
    assert "re-run the relevant skill procedure" in skill_prompt.lower()
    assert baseline_system != raw_system != skill_system
