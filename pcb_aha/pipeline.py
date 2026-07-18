from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Mapping, Sequence

from pcb_aha.config import AHAConfig
from pcb_aha.contracts import (
    AHAResult,
    AnswerBundle,
    BundleStatus,
    CCEADecision,
    ClauseLogic,
    DecisionStatus,
    InferenceInput,
    OptionClause,
    ProblemInstance,
    QuestionSemantics,
    QueryPolarity,
    SourceHypothesis,
)
from pcb_aha.ports import (
    ArtifactWriter,
    ExperienceStore,
    SkillStore,
    StructuredVLMClient,
    TaskAdapter,
    validate_task_adapter,
)
from pcb_aha.prompting import PromptComposer, compact_retry
from pcb_aha.reporting import summarize_results
from pcb_aha.stages.evidence_adjudication import (
    align_evidence_to_candidates,
    build_answer_bundles,
    normalize_atomic_observations,
    run_contrastive_tie,
    run_forced_choice,
    select_by_evidence,
    verify_atomic_observations,
)
from pcb_aha.stages.experience_admission import run_experience_admission
from pcb_aha.stages.hypothesis_generation import generate_source_hypothesis


AHA_VERSION = "v5.0"
CCEA_VERSION = "v4.2"


def _payload(response: Any) -> Mapping[str, Any]:
    payload = response.payload if hasattr(response, "payload") else response
    if not isinstance(payload, Mapping):
        raise ValueError("VLM response must contain a JSON object")
    return payload


def _media_paths(query: InferenceInput) -> Sequence[str]:
    return tuple(asset.uri for asset in query.media_assets)


def _answer_ids(hypotheses: Mapping[str, SourceHypothesis]) -> set[str]:
    return {
        card.locked_answer.answer_id
        for card in hypotheses.values()
        if card.locked_answer is not None
    }


def _has_disagreement(hypotheses: Mapping[str, SourceHypothesis]) -> bool:
    return len(_answer_ids(hypotheses)) >= 2


class AHAPipeline:
    """Task-neutral AHA orchestration; runtime owns all concrete dependencies."""

    def __init__(
        self,
        *,
        adapter: TaskAdapter,
        client: StructuredVLMClient,
        experience_store: ExperienceStore,
        skill_store: SkillStore,
        artifact_writer: ArtifactWriter,
        config: AHAConfig | None = None,
        prompt_composer: PromptComposer | None = None,
    ) -> None:
        validate_task_adapter(adapter)
        self.adapter = adapter
        self.client = client
        self.experience_store = experience_store
        self.skill_store = skill_store
        self.artifact_writer = artifact_writer
        self.config = config or AHAConfig()
        self.prompts = prompt_composer or PromptComposer(adapter)
        bind_runtime = getattr(adapter, "bind_runtime", None)
        if callable(bind_runtime):
            bind_runtime(client, self.config)

    def _json(
        self,
        *,
        system: str,
        prompt: str,
        query: InferenceInput,
        max_tokens: int,
        required_keys: set[str],
        image_paths: Sequence[str] | None = None,
    ) -> Mapping[str, Any]:
        return _payload(
            self.client.generate_json(
                prompt=prompt,
                repair_prompt=compact_retry(prompt),
                system=system,
                image_paths=tuple(image_paths or _media_paths(query)),
                max_tokens=max_tokens,
                required_keys=required_keys,
            )
        )

    def _generate_hypotheses(
        self, query: InferenceInput, admission: Any
    ) -> Dict[str, SourceHypothesis]:
        hypotheses: Dict[str, SourceHypothesis] = {}
        raw_payload = [
            dict(row.metadata.get("prompt_payload") or {
                "experience_id": row.experience.experience_id,
                "problem": row.experience.problem.to_dict(),
                "criteria": [criterion.to_dict() for criterion in row.criteria],
                "score": row.score,
            })
            for row in admission.raw_experiences
        ]
        skill_payload = list(admission.admitted_skills)
        validator_factory = getattr(self.adapter, "hypothesis_validator", None)
        for source in ("baseline", "raw", "skill"):
            if source == "skill" and not skill_payload:
                hypotheses[source] = SourceHypothesis(source, None, abstain=True)
                continue
            system, prompt = self.prompts.hypothesis(
                source,
                query,
                admitted_raw=raw_payload,
                admitted_skills=skill_payload,
            )
            response = self._json(
                system=system,
                prompt=prompt,
                query=query,
                max_tokens=self.config.token_budgets.candidate,
                required_keys=(
                    self.adapter.hypothesis_required_keys(source)
                    if callable(getattr(self.adapter, "hypothesis_required_keys", None))
                    else {"answer", "observations", "claims"}
                ),
                image_paths=(
                    tuple(_media_paths(query))
                    + tuple(
                        asset.uri
                        for admitted in admission.raw_experiences
                        for asset in admitted.experience.problem.media_assets
                    )
                    if source == "raw"
                    else _media_paths(query)
                ),
            )
            validator = (
                validator_factory(source, admission, query)
                if callable(validator_factory)
                else None
            )
            source_provenance = {"admission_applied": source != "baseline"}
            if source == "raw":
                source_provenance["raw_mode"] = (
                    "TRANSFER" if admission.raw_experiences else "CURRENT_ONLY"
                )
            hypotheses[source] = generate_source_hypothesis(
                source,
                response,
                query=query,
                parse_answer=self.adapter.parse_answer,
                validator=validator,
                provenance=source_provenance,
            )
            if (
                hypotheses[source].abstain
                and callable(getattr(self.adapter, "should_repair_hypothesis", None))
                and self.adapter.should_repair_hypothesis(source)
            ):
                system, repair_prompt = self.prompts.hypothesis_repair(
                    source,
                    query,
                    response,
                    admitted_raw=raw_payload,
                    admitted_skills=skill_payload,
                )
                repaired = self._json(
                    system=system,
                    prompt=repair_prompt,
                    query=query,
                    max_tokens=self.config.token_budgets.candidate,
                    required_keys=self.adapter.hypothesis_required_keys(source),
                    image_paths=_media_paths(query),
                )
                hypotheses[source] = generate_source_hypothesis(
                    source,
                    repaired,
                    query=query,
                    parse_answer=self.adapter.parse_answer,
                    validator=validator,
                    provenance={
                        "admission_applied": True,
                        "skill_candidate_repair_used": True,
                    },
                )
                if hypotheses[source].abstain:
                    raise ValueError("invalid hypothesis after one repair")
        return hypotheses

    def _compile_clauses(
        self,
        query: InferenceInput,
        hypotheses: Mapping[str, SourceHypothesis],
    ) -> Dict[str, Sequence[OptionClause]]:
        candidate_ids = _answer_ids(hypotheses)
        compiler = getattr(self.adapter.semantics_policy, "compile_clauses", None)
        if callable(compiler):
            return dict(compiler(query, candidate_ids))
        answer_by_id = {
            card.locked_answer.answer_id: card.locked_answer
            for card in hypotheses.values()
            if card.locked_answer is not None
        }
        return {
            candidate_id: [
                OptionClause(
                    f"{candidate_id}:clause:1",
                    candidate_id,
                    answer_by_id[candidate_id].content,
                    ClauseLogic.AND_REQUIRED,
                )
            ]
            for candidate_id in candidate_ids
        }

    def _adjudicate(
        self,
        query: InferenceInput,
        hypotheses: Mapping[str, SourceHypothesis],
    ) -> tuple[CCEADecision, Dict[str, Any]]:
        candidate_ids = _answer_ids(hypotheses)
        if not candidate_ids:
            raise ValueError("CCEA requires at least one locked candidate")
        clauses = self._compile_clauses(query, hypotheses)
        observations = normalize_atomic_observations(hypotheses)
        system, prompt = self.prompts.verify_observations(query, observations)
        verification = self._json(
            system=system,
            prompt=prompt,
            query=query,
            max_tokens=self.config.token_budgets.observation_verification,
            required_keys={"verification"},
        )
        verified = verify_atomic_observations(observations, verification)
        verified_ids = {
            row.observation_id for row in verified if row.status.value == "VERIFIED"
        }

        system, prompt = self.prompts.alignment(
            query, sorted(candidate_ids), clauses, verified
        )
        primary_payload = self._json(
            system=system,
            prompt=prompt,
            query=query,
            max_tokens=self.config.token_budgets.alignment,
            required_keys={"query_mode", "arguments", "alignments"},
        )
        primary = align_evidence_to_candidates(
            primary_payload,
            clauses=clauses,
            verified_observation_ids=verified_ids,
        )
        final_alignment = primary
        audit = None
        if _has_disagreement(hypotheses):
            system, prompt = self.prompts.alignment(
                query,
                sorted(candidate_ids),
                clauses,
                verified,
                primary={
                    "query_mode": primary["query_mode"].value,
                    "alignments": primary["alignments"],
                },
            )
            audit_payload = self._json(
                system=system,
                prompt=prompt,
                query=query,
                max_tokens=self.config.token_budgets.alignment,
                required_keys={"query_mode", "arguments", "alignments"},
            )
            audit = align_evidence_to_candidates(
                audit_payload,
                clauses=clauses,
                verified_observation_ids=verified_ids,
                argument_prefix="R",
            )
            final_alignment = audit

        semantics = QuestionSemantics(
            final_alignment["query_mode"],
            "alignment_audit_vlm" if audit is not None else "primary_alignment_vlm",
        )
        bundles = build_answer_bundles(
            candidate_ids,
            clauses,
            final_alignment["alignments"],
            semantics=semantics,
        )
        special_ids: set[str] = set()
        special_resolver = getattr(
            self.adapter.semantics_policy, "evaluate_special_candidates", None
        )
        if callable(special_resolver):
            special_bundles = dict(
                special_resolver(
                    query,
                    candidate_ids,
                    clauses,
                    final_alignment["alignments"],
                    semantics,
                )
            )
            special_ids = set(special_bundles)
            bundles.update(special_bundles)

        decision = select_by_evidence(
            bundles,
            proposed_answers=candidate_ids,
            special_candidate_ids=special_ids,
        )
        if decision.diagnostics.get("needs_contrastive"):
            system, prompt = self.prompts.compare(
                query, decision.tied_answers, clauses, verified, forced=False
            )
            contrastive = self._json(
                system=system,
                prompt=prompt,
                query=query,
                max_tokens=self.config.token_budgets.contrastive,
                required_keys={"winner"},
            )
            decision = run_contrastive_tie(decision, contrastive)
        if decision.status is DecisionStatus.UNRESOLVED and decision.tied_answers:
            system, prompt = self.prompts.compare(
                query, decision.tied_answers, clauses, verified, forced=True
            )
            forced = self._json(
                system=system,
                prompt=prompt,
                query=query,
                max_tokens=self.config.token_budgets.contrastive,
                required_keys={"winner"},
            )
            decision = run_forced_choice(decision, forced)
        return decision, {
            "clauses": clauses,
            "atomic_observations": observations,
            "verified_observations": verified,
            "primary_alignment": primary,
            "alignment_audit": audit,
            "final_alignment": final_alignment,
            "bundles": bundles,
        }

    def run_problem(self, problem: ProblemInstance) -> AHAResult:
        query = problem.to_inference_input()
        admission = run_experience_admission(
            query,
            policy=self.adapter.admission_policy,
            raw_experiences=self.experience_store.list_for(query),
            skill_records=self.skill_store.list_for(query),
        )
        hypotheses = self._generate_hypotheses(query, admission)
        decision, adjudication = self._adjudicate(query, hypotheses)
        result = AHAResult(
            sample_id=problem.sample_id,
            gold_answer=problem.gold_answer,
            hypotheses=hypotheses,
            decision=decision,
            admission={
                "raw_experiences": [row.to_dict() for row in admission.raw_experiences],
                "admitted_skills": list(admission.admitted_skills),
                "audits": dict(admission.audits),
                "diagnostics": dict(admission.diagnostics),
            },
            adjudication=adjudication,
        )
        self.artifact_writer.write_trace(result.to_dict())
        return result

    def run(self, problems: Sequence[ProblemInstance]) -> Dict[str, Any]:
        results = [self.run_problem(problem) for problem in problems]
        report = summarize_results(results, adapter=self.adapter)
        report.update({
            "aha_version": AHA_VERSION,
            "ccea_version": CCEA_VERSION,
            "adapter": self.adapter.identity,
            "llm_calls": self.client.call_stats(),
        })
        self.artifact_writer.write_report(report)
        return report
