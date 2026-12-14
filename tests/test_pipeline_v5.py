import unittest

from eviscale.adapters.reference_text_qa import ReferenceTextQAAdapter
from eviscale.contracts import AnswerValue, AtomicEvidence
from eviscale.pipeline import EviScalePipeline
from eviscale.prompting import CCEAPromptMask, PromptComposer
from eviscale.contracts import ClauseLogic, OptionClause


class EmptyStore:
    def list_for(self, query):
        return ()


class Writer:
    def __init__(self):
        self.traces = []
        self.report = None

    def write_trace(self, payload):
        self.traces.append(payload)

    def write_report(self, payload):
        self.report = payload


class FakeClient:
    def __init__(self, answer_id):
        self.answer_id = answer_id
        self.prompts = []

    def generate_json(self, **kwargs):
        self.prompts.append(kwargs["prompt"])
        required = kwargs["required_keys"]
        if required == {"answer", "evidence"}:
            import json

            payload, _ = json.JSONDecoder().raw_decode(kwargs["prompt"])
            asset_id = payload["image_sequence"][0]["asset_id"]
            return {
                "answer": "Blue",
                "evidence": [{
                    "local_id": "E1",
                    "evidence_type": "VISUAL_FACT",
                    "content": "The text states blue.",
                    "dimension": "text",
                    "groundings": [{
                        "asset_id": asset_id,
                        "region_description": "question text",
                        "bbox_norm": None,
                    }],
                    "transfer_condition": "",
                    "transfer_limit": "",
                    "skill_id": "",
                    "applicability": "",
                    "failure_boundary": "",
                }],
            }
        if required == {"merge_groups"}:
            return {"merge_groups": []}
        if "decisive_evidence_ids" in required:
            import json

            payload, _ = json.JSONDecoder().raw_decode(kwargs["prompt"])
            return {
                "clause_id": payload["clause"]["clause_id"],
                "truth": "ENTAILED",
                "decisive_evidence_ids": [
                    payload["atomic_evidence"][0]["evidence_id"]
                ],
                "opposing_evidence_ids": [],
                "rejected_evidence": [],
                "nei_reason": None,
            }
        raise AssertionError(required)

    def call_stats(self):
        return {"count": len(self.prompts)}


class PipelineTests(unittest.TestCase):
    def test_clause_prompt_contains_flat_anonymous_verdict_schema(self):
        adapter = ReferenceTextQAAdapter()
        query = adapter.to_problem({
            "sample_id": "schema", "question": "Question", "gold_answer": "answer"
        }).to_inference_input()
        clause = OptionClause("candidate:clause:1", "candidate", "answer", ClauseLogic.AND_REQUIRED)
        clauses = {"candidate": [clause]}
        mask = CCEAPromptMask.create(query, {"candidate"}, clauses, opaque=True)
        _, prompt = PromptComposer(adapter).clause_verifier(
            [AtomicEvidence("AE1", "answer", "text", ["baseline"])],
            clause,
            mask=mask,
        )
        self.assertIn('"clause": {', prompt)
        self.assertNotIn("candidate:clause:1", prompt)
        self.assertIn('"truth": "NEI"', prompt)
        self.assertIn('"decisive_evidence_ids": []', prompt)

    def test_text_qa_runs_end_to_end_without_gold_leakage(self):
        adapter = ReferenceTextQAAdapter()
        problem = adapter.to_problem({
            "sample_id": "qa-1",
            "question": "What color is explicitly stated? The text says blue.",
            "gold_answer": "Blue",
        })
        answer_id = AnswerValue.for_qa("Blue").answer_id
        client = FakeClient(answer_id)
        writer = Writer()
        pipeline = EviScalePipeline(
            adapter=adapter,
            client=client,
            experience_store=EmptyStore(),
            skill_store=EmptyStore(),
            artifact_writer=writer,
        )

        report = pipeline.run([problem])

        self.assertEqual(report["eviscale_version"], "v6.0")
        self.assertEqual(
            report["ccea_version"], "v5.0-source-grounded-clause-v1"
        )
        self.assertEqual(writer.traces[0]["decision"]["final_answer"], answer_id)
        self.assertTrue(writer.traces[0]["adjudication"]["clause_prompt_mask"]["opaque"])
        self.assertEqual(len(writer.traces), 1)
        self.assertNotIn("gold_answer", "\n".join(client.prompts))


if __name__ == "__main__":
    unittest.main()
