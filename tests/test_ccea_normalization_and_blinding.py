import json

from eviscale.adapters.task2 import Task2Adapter
from eviscale.contracts import (
    AnswerValue,
    ClauseLogic,
    ClauseParseDiagnostic,
    OptionClause,
    SourceHypothesis,
)
from eviscale.pipeline import EviScalePipeline
from eviscale.prompting import CCEAPromptMask, PromptComposer


class FixedSemanticParser:
    def initialize(self):
        pass

    def lemmas(self, text):
        return text.lower().replace("?", "").split()

    def parse_option(self, answer, text):
        return (
            [OptionClause(f"{answer}_CL1", answer, text, ClauseLogic.ATOMIC, 0, len(text))],
            ClauseParseDiagnostic(answer, False, "", []),
        )


class EmptyStore:
    def list_for(self, query):
        return ()


class Writer:
    def write_trace(self, payload):
        pass

    def write_report(self, payload):
        pass


class ClauseClient:
    def __init__(self, truth):
        self.truth = truth
        self.calls = []

    @staticmethod
    def _payload(prompt):
        payload, _ = json.JSONDecoder().raw_decode(prompt)
        return payload

    def generate_json(self, **kwargs):
        self.calls.append(kwargs)
        assert "decisive_evidence_ids" in kwargs["required_keys"]
        assert kwargs["image_paths"] == ("x.png",)
        payload = self._payload(kwargs["prompt"])
        return {
            "clause_id": payload["clause"]["clause_id"],
            "truth": self.truth,
            "decisive_evidence_ids": [
                payload["atomic_evidence"][0]["evidence_id"]
            ],
            "opposing_evidence_ids": [],
            "rejected_evidence": [],
            "nei_reason": None,
        }

    def call_stats(self):
        return {"count": len(self.calls)}


def _task2_case():
    adapter = Task2Adapter(semantic_parser=FixedSemanticParser())
    problem = adapter.to_problem({
        "sample_id": "blind-audit",
        "question": "Which description is correct?",
        "options": [["A", "One pin"], ["B", "Two pins"], ["C", "Three pins"]],
        "image_path": "x.png",
    })
    option = next(row for row in problem.options if row.option_id == "B")
    hypotheses = {
        "baseline": SourceHypothesis(
            "baseline",
            AnswerValue.for_option(option),
            observations=[{"text": "Two pins are visible", "dimension": "pin_count"}],
        )
    }
    return adapter, problem, hypotheses


def test_ccea_mask_hides_clause_ids_and_decodes_verdicts_and_winner():
    adapter, problem, _ = _task2_case()
    query = problem.to_inference_input()
    clauses = {
        "A": [OptionClause("A_CL1", "A", "One pin", ClauseLogic.ATOMIC, 0, 7)],
        "B": [OptionClause("B_CL1", "B", "Two pins", ClauseLogic.ATOMIC, 0, 8)],
    }
    mask = CCEAPromptMask.create(query, {"A", "B"}, clauses)

    _, prompt = PromptComposer(adapter).clause_verifier(
        [], clauses["B"][0], mask=mask
    )
    payload, _ = json.JSONDecoder().raw_decode(prompt)
    clause_alias = mask.encode_clause("B_CL1")
    candidate_alias = mask.encode_candidate("B")

    assert "B_CL1" not in prompt
    assert payload["clause"]["clause_id"] == mask.encode_clause("B_CL1")
    decoded = mask.decode_clause_verdict({
        "clause_id": clause_alias,
        "truth": "ENTAILED",
        "decisive_evidence_ids": ["AE1"],
    })
    assert decoded["clause_id"] == "B_CL1"
    assert mask.decode_winner({"winner": candidate_alias})["winner"] == "B"


def test_clause_verifier_audits_special_ruleout_clauses_independently():
    adapter, problem, _ = _task2_case()
    query = problem.to_inference_input()
    clauses = {
        answer: [OptionClause(
            f"{answer}_CL1",
            answer,
            f"Option {answer} text",
            ClauseLogic.ATOMIC,
        )]
        for answer in ("A", "B", "C")
    }
    mask = CCEAPromptMask.create(query, {"E"}, clauses)

    prompt_clause_ids = set()
    for rows in clauses.values():
        _, prompt = PromptComposer(adapter).clause_verifier(
            [], rows[0], mask=mask
        )
        payload, _ = json.JSONDecoder().raw_decode(prompt)
        prompt_clause_ids.add(payload["clause"]["clause_id"])

    assert prompt_clause_ids == {
        mask.encode_clause(f"{answer}_CL1") for answer in clauses
    }


def test_grounded_all_invalid_requires_one_clause_verifier_call_without_same_round_audit():
    adapter, problem, hypotheses = _task2_case()
    client = ClauseClient("CONTRADICTED")
    pipeline = EviScalePipeline(
        adapter=adapter,
        client=client,
        experience_store=EmptyStore(),
        skill_store=EmptyStore(),
        artifact_writer=Writer(),
    )

    decision, adjudication = pipeline._adjudicate(
        problem.to_inference_input(), hypotheses, defer_grounded_all_invalid=True
    )

    assert len(client.calls) == 1
    assert decision.final_answer is None
    assert decision.diagnostics["audit_retry_required"] is True
    assert adjudication["grounded_all_invalid"] is True
