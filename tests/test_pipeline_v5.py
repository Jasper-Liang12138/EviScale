import unittest

from pcb_aha.adapters.reference_text_qa import ReferenceTextQAAdapter
from pcb_aha.contracts import AnswerValue
from pcb_aha.pipeline import AHAPipeline
from pcb_aha.prompting import PromptComposer
from pcb_aha.contracts import ClauseLogic, OptionClause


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
        if "answer" in required:
            return {
                "answer": "Blue",
                "observations": [{"text": "The word blue is stated", "dimension": "text"}],
                "claims": [],
            }
        if required == {"verification"}:
            return {
                "verification": [{
                    "id": "AO1",
                    "status": "VERIFIED",
                    "visible_evidence": "The input states blue",
                }]
            }
        if required == {"query_mode", "arguments", "alignments"}:
            clause_id = f"{self.answer_id}:clause:1"
            return {
                "query_mode": "SELECT_TRUE",
                "arguments": [{
                    "id": "ARG0",
                    "observation_ids": ["AO1"],
                    "dimension": "text",
                    "answer": self.answer_id,
                    "clause_id": clause_id,
                }],
                "alignments": {
                    self.answer_id: {
                        clause_id: {"status": "SUPPORTS", "argument_ids": ["ARG0"]}
                    }
                },
            }
        raise AssertionError(required)

    def call_stats(self):
        return {"count": len(self.prompts)}


class PipelineTests(unittest.TestCase):
    def test_alignment_prompt_contains_candidate_scoped_json_schema(self):
        adapter = ReferenceTextQAAdapter()
        query = adapter.to_problem({
            "sample_id": "schema", "question": "Question", "gold_answer": "answer"
        }).to_inference_input()
        clause = OptionClause("candidate:clause:1", "candidate", "answer", ClauseLogic.AND_REQUIRED)
        _, prompt = PromptComposer(adapter).alignment(
            query, ["candidate"], {"candidate": [clause]}, []
        )
        self.assertIn('"arguments": [', prompt)
        self.assertIn('"candidate:clause:1": {', prompt)
        self.assertIn('"status": "SUPPORTS|REFUTES|NEI"', prompt)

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
        pipeline = AHAPipeline(
            adapter=adapter,
            client=client,
            experience_store=EmptyStore(),
            skill_store=EmptyStore(),
            artifact_writer=writer,
        )

        report = pipeline.run([problem])

        self.assertEqual(report["aha_version"], "v5.0")
        self.assertEqual(report["ccea_version"], "v4.2")
        self.assertEqual(writer.traces[0]["decision"]["final_answer"], answer_id)
        self.assertEqual(len(writer.traces), 1)
        self.assertNotIn("gold_answer", "\n".join(client.prompts))


if __name__ == "__main__":
    unittest.main()
