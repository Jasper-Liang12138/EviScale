import inspect

from eviscale import pipeline
from eviscale.prompting import CCEAPromptMask, PromptComposer
from eviscale.adapters.reference_text_qa import ReferenceTextQAAdapter
from eviscale.contracts import ClauseLogic, OptionClause


def test_pipeline_uses_adapter_owned_semantics_without_task_hardcoding():
    source = inspect.getsource(pipeline)
    assert "StanzaSemanticParser" not in source
    assert "task2" not in source.lower()


def test_clause_prompt_does_not_expose_or_ask_for_query_polarity():
    adapter = ReferenceTextQAAdapter()
    query = adapter.to_problem({
        "sample_id": "x", "question": "Which statement?", "gold_answer": "x"
    }).to_inference_input()
    clauses = {
        "candidate": [
            OptionClause("candidate:clause:1", "candidate", "x", ClauseLogic.ATOMIC)
        ]
    }

    mask = CCEAPromptMask.create(query, {"candidate"}, clauses, opaque=True)
    _, prompt = PromptComposer(adapter).clause_verifier(
        [], clauses["candidate"][0], mask=mask
    )

    assert '"query_mode"' not in prompt
    assert "query polarity" not in prompt.lower()
    assert '"logic"' not in prompt
