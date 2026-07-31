import hashlib
import inspect
import unittest

import eviscale.contracts as contracts


class AnswerValueTests(unittest.TestCase):
    def test_qa_and_mcq_answers_have_stable_mode_specific_ids(self):
        answer_value = contracts.AnswerValue.for_qa("  Four   PINs\n")
        equivalent = contracts.AnswerValue.for_qa("four pins")
        option = contracts.AnswerOption(option_id="B", content="Four pins")
        mcq_answer = contracts.AnswerValue.for_option(option)

        expected_id = hashlib.sha256(b"four pins").hexdigest()
        self.assertEqual(answer_value.answer_id, expected_id)
        self.assertEqual(answer_value, equivalent)
        self.assertEqual(answer_value.to_dict(), {"answer_id": expected_id, "content": "four pins", "option_id": None})
        self.assertEqual(mcq_answer.answer_id, "B")
        self.assertEqual(mcq_answer.option_id, "B")
        self.assertEqual(mcq_answer.content, "Four pins")

    def test_answer_value_rejects_ids_that_do_not_match_its_mode(self):
        with self.assertRaises(ValueError):
            contracts.AnswerValue(answer_id="wrong", content="four pins")
        with self.assertRaises(ValueError):
            contracts.AnswerValue(answer_id="A", content="Four pins", option_id="B")

    def test_qa_direct_construction_canonicalizes_serialized_content(self):
        expected_id = hashlib.sha256(b"four pins").hexdigest()

        answer = contracts.AnswerValue(
            answer_id=expected_id,
            content="  Four   PINs\n",
        )

        self.assertEqual(answer.content, "four pins")
        self.assertEqual(
            answer.to_dict(),
            {"answer_id": expected_id, "content": "four pins", "option_id": None},
        )

    def test_qa_from_dict_canonicalizes_serialized_content(self):
        expected_id = hashlib.sha256(b"four pins").hexdigest()

        answer = contracts.AnswerValue.from_dict(
            {
                "answer_id": expected_id,
                "content": "  Four   PINs\n",
                "option_id": None,
            }
        )

        self.assertEqual(answer, contracts.AnswerValue.for_qa("four pins"))
        self.assertEqual(answer.to_dict()["content"], "four pins")


class AnswerModeTests(unittest.TestCase):
    def test_public_modes_use_free_form_and_multiple_choice_names(self):
        self.assertEqual(
            list(contracts.AnswerMode),
            [
                contracts.AnswerMode.FREE_FORM,
                contracts.AnswerMode.MULTIPLE_CHOICE,
            ],
        )
        self.assertEqual(contracts.AnswerMode.FREE_FORM.value, "free_form")
        self.assertEqual(
            contracts.AnswerMode.MULTIPLE_CHOICE.value,
            "multiple_choice",
        )
        self.assertNotIn("QA", contracts.AnswerMode.__members__)
        self.assertNotIn("MCQ", contracts.AnswerMode.__members__)


class ProblemInstanceTests(unittest.TestCase):
    def test_inference_projection_contains_inputs_but_excludes_gold(self):
        capabilities = contracts.TaskCapabilities(
            modalities=(contracts.Modality.TEXT, contracts.Modality.IMAGE),
            answer_mode=contracts.AnswerMode.MULTIPLE_CHOICE,
        )
        image = contracts.MediaAsset(
            asset_id="front",
            modality=contracts.Modality.IMAGE,
            uri="images/board.png",
            mime_type="image/png",
        )
        option = contracts.AnswerOption(option_id="A", content="Two layers")
        problem = contracts.ProblemInstance(
            sample_id="pcb-1",
            task="board_qa",
            question="How many layers?",
            capabilities=capabilities,
            media_assets=(image,),
            options=(option,),
            gold_answer=contracts.AnswerValue.for_option(option),
            split="test",
        )

        inference = problem.to_inference_input()

        self.assertIsInstance(inference, contracts.InferenceInput)
        self.assertEqual(inference.sample_id, "pcb-1")
        self.assertEqual(inference.media_assets, (image,))
        self.assertEqual(inference.options, (option,))
        self.assertFalse(hasattr(inference, "gold_answer"))
        self.assertNotIn("gold_answer", inference.to_dict())
        self.assertEqual(
            inference.to_dict()["capabilities"]["answer_mode"],
            "multiple_choice",
        )


class SourceHypothesisTests(unittest.TestCase):
    def test_locked_answer_is_structured_and_has_no_legacy_payload_aliases(self):
        answer = contracts.AnswerValue.for_qa("  Solder bridge ")

        hypothesis = contracts.SourceHypothesis.from_payload(
            "baseline",
            {"locked_answer": answer.to_dict(), "reason": "visible bridge"},
        )
        legacy = contracts.SourceHypothesis.from_payload(
            "baseline",
            {"answer": "B", "final_answer": "C"},
        )

        self.assertEqual(hypothesis.locked_answer, answer)
        self.assertEqual(hypothesis.to_dict()["locked_answer"], answer.to_dict())
        self.assertIsNone(legacy.locked_answer)


class ExperienceContractTests(unittest.TestCase):
    def test_admitted_experience_serializes_candidate_and_transfer_criteria(self):
        capabilities = contracts.TaskCapabilities(
            modalities=(contracts.Modality.TEXT,),
            answer_mode=contracts.AnswerMode.FREE_FORM,
        )
        inference = contracts.InferenceInput(
            sample_id="history-1",
            task="fault_qa",
            question="What is the fault?",
            capabilities=capabilities,
        )
        answer = contracts.AnswerValue.for_qa("Open circuit")
        candidate = contracts.CandidateExpression(
            source="baseline",
            answer=answer,
            reason="trace discontinuity",
            evidence=("broken trace",),
        )
        experience = contracts.ExperienceRecord(
            experience_id="exp-1",
            problem=inference,
            answer=answer,
            candidate=candidate,
        )
        criterion = contracts.TransferCriterion(
            name="same_fault_pattern",
            score=0.8,
            reason="matching discontinuity",
        )
        admitted = contracts.AdmittedExperience(
            experience=experience,
            criteria=(criterion,),
            score=0.8,
        )

        payload = admitted.to_dict()

        self.assertEqual(payload["experience"]["candidate"]["answer"], answer.to_dict())
        self.assertEqual(payload["criteria"][0]["name"], "same_fault_pattern")
        self.assertEqual(payload["score"], 0.8)


class PortContractTests(unittest.TestCase):
    def test_ports_are_task_neutral_runtime_protocols(self):
        from eviscale import ports

        protocol_names = (
            "DatasetCodec",
            "AdmissionPolicy",
            "SemanticsPolicy",
            "EvidencePolicy",
            "TaskAdapter",
            "StructuredVLMClient",
        )

        for name in protocol_names:
            protocol = getattr(ports, name)
            self.assertTrue(getattr(protocol, "_is_protocol", False), name)
            self.assertTrue(getattr(protocol, "_is_runtime_protocol", False), name)
        self.assertNotIn("task2", inspect.getsource(ports).lower())

    def test_task_adapter_composes_all_task_policies_and_dataset_codec(self):
        from eviscale import ports

        task_capabilities = contracts.TaskCapabilities(
            modalities=(contracts.Modality.TEXT,),
            answer_mode=contracts.AnswerMode.FREE_FORM,
        )

        class OldShapeAdapter:
            identity = "old-shape"
            capabilities = task_capabilities

            def to_problem(self, record):
                raise NotImplementedError

            def format_input(self, query):
                raise NotImplementedError

            def parse_answer(self, payload, query):
                raise NotImplementedError

        class Codec:
            def load(self, source):
                return ()

            def dump(self, instances, destination):
                return None

        class Admission:
            def admit(self, query, experiences):
                return ()

        class Semantics:
            def analyze(self, query):
                return {}

        class Evidence:
            def assess(self, query, candidates):
                return {}

        codec_instance = Codec()
        admission_instance = Admission()
        semantics_instance = Semantics()
        evidence_instance = Evidence()

        class ComposedAdapter(OldShapeAdapter):
            dataset_codec = codec_instance
            admission_policy = admission_instance
            semantics_policy = semantics_instance
            evidence_policy = evidence_instance

        adapter = ComposedAdapter()

        self.assertFalse(isinstance(OldShapeAdapter(), ports.TaskAdapter))
        self.assertIsInstance(adapter, ports.TaskAdapter)
        self.assertEqual(adapter.identity, "old-shape")
        self.assertIs(adapter.dataset_codec, codec_instance)
        self.assertIs(adapter.admission_policy, admission_instance)
        self.assertIs(adapter.semantics_policy, semantics_instance)
        self.assertIs(adapter.evidence_policy, evidence_instance)

    def test_validate_task_adapter_accepts_conforming_nested_components(self):
        from eviscale import ports

        adapter, _ = self._make_adapter()

        self.assertIsNone(ports.validate_task_adapter(adapter))

    def test_validate_task_adapter_rejects_each_malformed_nested_component(self):
        from eviscale import ports

        component_protocols = {
            "dataset_codec": ports.DatasetCodec,
            "admission_policy": ports.AdmissionPolicy,
            "semantics_policy": ports.SemanticsPolicy,
            "evidence_policy": ports.EvidencePolicy,
        }
        for component_name, component_protocol in component_protocols.items():
            with self.subTest(component=component_name):
                adapter, components = self._make_adapter()
                components[component_name] = object()
                setattr(adapter, component_name, components[component_name])

                with self.assertRaisesRegex(
                    TypeError,
                    f"{component_name}.*{component_protocol.__name__}",
                ):
                    ports.validate_task_adapter(adapter)

    @staticmethod
    def _make_adapter():
        task_capabilities = contracts.TaskCapabilities(
            modalities=(contracts.Modality.TEXT,),
            answer_mode=contracts.AnswerMode.FREE_FORM,
        )

        class Codec:
            def load(self, source):
                return ()

            def dump(self, instances, destination):
                return None

        class Admission:
            def admit(self, query, experiences):
                return ()

        class Semantics:
            def analyze(self, query):
                return {}

        class Evidence:
            def assess(self, query, candidates):
                return {}

        components = {
            "dataset_codec": Codec(),
            "admission_policy": Admission(),
            "semantics_policy": Semantics(),
            "evidence_policy": Evidence(),
        }

        class Adapter:
            identity = "adapter"
            capabilities = task_capabilities

            def to_problem(self, record):
                raise NotImplementedError

            def format_input(self, query):
                raise NotImplementedError

            def parse_answer(self, payload, query):
                raise NotImplementedError

        adapter = Adapter()
        for name, component in components.items():
            setattr(adapter, name, component)
        return adapter, components


if __name__ == "__main__":
    unittest.main()
