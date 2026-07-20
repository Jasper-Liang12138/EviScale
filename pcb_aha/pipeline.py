from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Any, Dict, Mapping, Sequence

from pcb_aha.config import AHAConfig
from pcb_aha.budgeting import (
    evidence_fusion_output_tokens,
    estimate_text_tokens,
)
from pcb_aha.contracts import (
    AHAResult,
    AuditRoundRecord,
    AnswerBundle,
    BundleStatus,
    CCEADecision,
    ClauseLogic,
    ClauseTruth,
    DecisionStatus,
    InferenceInput,
    InvalidAnswerAudit,
    OptionClause,
    ProblemInstance,
    QuestionSemantics,
    QueryPolarity,
    SourceHypothesis,
    SemanticSpec,
)
from pcb_aha.ports import (
    ArtifactWriter,
    ExperienceStore,
    SkillStore,
    StructuredVLMClient,
    TaskAdapter,
    validate_task_adapter,
)
from pcb_aha.evidence_fusion import (
    EvidenceFusionResult,
    apply_evidence_fusion,
    collect_evidence_proposals,
    evidence_fusion_schema,
)
from pcb_aha.grounded_evidence import (
    parse_source_evidence,
    source_grounded_schema,
)
from pcb_aha.prompting import CCEAPromptMask, PromptComposer, compact_retry
from pcb_aha.reporting import summarize_results
from pcb_aha.stages.evidence_adjudication import (
    build_invalid_answer_audits,
    build_answer_bundles,
    clause_verdict_schema,
    parse_clause_verdict,
    run_contrastive_tie,
    run_forced_choice,
    select_by_evidence,
)
from pcb_aha.stages.experience_admission import run_experience_admission
from pcb_aha.stages.hypothesis_generation import generate_source_hypothesis


AHA_VERSION = "v6.0"
CCEA_VERSION = "v5.0-source-grounded-clause-v1"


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
        retry_max_tokens: int | None = None,
        required_keys: set[str],
        image_paths: Sequence[str] | None = None,
        response_schema: Mapping[str, Any] | None = None,
        repair_json: bool = True,
        sampling_role: str,
    ) -> Mapping[str, Any]:
        sampling = self.config.sampling.for_role(sampling_role)
        return _payload(
            self.client.generate_json(
                prompt=prompt,
                repair_prompt=compact_retry(prompt) if repair_json else None,
                system=system,
                image_paths=tuple(
                    _media_paths(query) if image_paths is None else image_paths
                ),
                max_tokens=max_tokens,
                retry_max_tokens=retry_max_tokens,
                required_keys=required_keys,
                response_schema=response_schema,
                **sampling.to_kwargs(),
            )
        )

    def _fuse_evidence(
        self,
        query: InferenceInput,
        hypotheses: Mapping[str, SourceHypothesis],
    ) -> EvidenceFusionResult:
        proposals = collect_evidence_proposals(query.sample_id, hypotheses)
        if len(proposals) <= 1:
            result = apply_evidence_fusion(
                query.sample_id, proposals, {"merge_groups": []}
            )
            result.diagnostics["vlm_skipped"] = True
            return result
        system, prompt = self.prompts.plan_evidence_fusion(proposals)
        input_budget = {
            "estimated_input_tokens": estimate_text_tokens(prompt),
            "input_token_limit": self.config.input_budgets.evidence_fusion,
        }
        input_budget["protected_over_budget"] = (
            input_budget["estimated_input_tokens"] > input_budget["input_token_limit"]
        )
        try:
            payload = self._json(
                system=system,
                prompt=prompt,
                query=query,
                max_tokens=evidence_fusion_output_tokens(len(proposals)),
                retry_max_tokens=self.config.token_budgets.evidence_fusion_retry,
                required_keys={"merge_groups"},
                image_paths=(),
                response_schema=evidence_fusion_schema([
                    row.proposal_id for row in proposals
                ]),
                sampling_role="evidence_fusion",
            )
            result = apply_evidence_fusion(query.sample_id, proposals, payload)
        except Exception as error:
            result = apply_evidence_fusion(
                query.sample_id,
                proposals,
                {"merge_groups": []},
                fallback_reason=f"{type(error).__name__}:{error}",
            )
        result.diagnostics["vlm_skipped"] = False
        result.diagnostics["input_budget"] = input_budget
        return result

    @staticmethod
    def _raw_prompt_payload(admission: Any) -> list[Dict[str, Any]]:
        payload = []
        for admitted in list(admission.raw_experiences)[:2]:
            filtered = dict(admitted.metadata.get("prompt_payload") or {})
            filtered.pop("historical_answer", None)
            filtered.pop("historical_options", None)
            payload.append({
                "experience_id": admitted.experience.experience_id,
                "historical_question": (
                    filtered.get("historical_question")
                    or admitted.experience.problem.question
                ),
                "historical_label_text": admitted.experience.answer.content,
                "visual_signature": filtered.get("visual_signature", {}),
                "raw_transfer_used": bool(filtered.get("raw_transfer_used", True)),
                "blocked_fields": list(filtered.get("blocked_fields", [])),
                "partial_fields": list(filtered.get("partial_fields", [])),
                "retrieval_rank": admitted.metadata.get("raw_retrieval_rank"),
            })
        return payload

    @staticmethod
    def _source_assets(
        source: str, query: InferenceInput, admission: Any
    ) -> tuple[list[Dict[str, Any]], tuple[str, ...], tuple[str, ...]]:
        assets: list[Dict[str, Any]] = []
        paths: list[str] = []
        current_ids: list[str] = []
        for asset in query.media_assets:
            alias = f"current:{asset.asset_id}"
            assets.append({
                "asset_id": alias,
                "role": "CURRENT",
                "modality": asset.modality.value,
            })
            paths.append(asset.uri)
            current_ids.append(alias)
        if not assets:
            assets.append({
                "asset_id": "current:text",
                "role": "CURRENT",
                "modality": "text",
            })
            current_ids.append("current:text")
        if source == "raw":
            for admitted in list(admission.raw_experiences)[:2]:
                sample_id = admitted.experience.problem.sample_id
                for asset in admitted.experience.problem.media_assets:
                    alias = f"historical:{sample_id}:{asset.asset_id}"
                    assets.append({
                        "asset_id": alias,
                        "role": "HISTORICAL",
                        "sample_id": sample_id,
                        "modality": asset.modality.value,
                    })
                    paths.append(asset.uri)
        return assets, tuple(paths), tuple(current_ids)

    def _source_grounded_for_source(
        self,
        source: str,
        query: InferenceInput,
        admission: Any,
        *,
        raw_payload: Sequence[Mapping[str, Any]],
        skill_payload: Sequence[Mapping[str, Any]],
        audit_feedback: Mapping[str, Any] | None,
        excluded_answer_ids: set[str],
    ) -> SourceHypothesis:
        started = time.perf_counter()
        assets, image_paths, current_asset_ids = self._source_assets(
            source, query, admission
        )
        allowed_asset_ids = [str(row["asset_id"]) for row in assets]
        allowed_answers = [
            option.option_id for option in query.options
            if option.option_id not in excluded_answer_ids
        ]
        if not query.options:
            allowed_answers = []

        def request(invalid_payload: Mapping[str, Any] | None = None):
            system, prompt, budget_diagnostics = self.prompts.source_grounded_hypothesis(
                source,
                query,
                assets=assets,
                admitted_raw=raw_payload,
                admitted_skills=skill_payload,
                audit_feedback=audit_feedback,
                excluded_answer_ids=sorted(excluded_answer_ids),
                input_token_limit=self.config.input_budgets.shg(source),
                invalid_payload=invalid_payload,
            )
            response = self._json(
                system=system,
                prompt=prompt,
                query=query,
                max_tokens=self.config.token_budgets.shg(source),
                retry_max_tokens=self.config.token_budgets.shg_retry(source),
                required_keys={"answer", "evidence"},
                image_paths=image_paths,
                response_schema=source_grounded_schema(
                    source=source,
                    allowed_asset_ids=allowed_asset_ids,
                    allowed_answers=allowed_answers,
                ),
                sampling_role=f"{source}_shg",
            )
            bundle = parse_source_evidence(
                sample_id=query.sample_id,
                source=source,
                payload=response,
                allowed_asset_ids=allowed_asset_ids,
                current_asset_ids=current_asset_ids,
            )
            if response.get("answer") is None or not bundle.evidence:
                return SourceHypothesis(
                    source,
                    None,
                    evidence_bundle=bundle,
                    abstain=True,
                    diagnostics=["no_answer_supported_by_grounded_evidence"],
                ), response
            card = generate_source_hypothesis(
                source,
                {
                    "answer": response.get("answer"),
                    "evidence_ids": [row.evidence_id for row in bundle.evidence],
                },
                query=query,
                parse_answer=self.adapter.parse_answer,
                provenance={
                    "admission_applied": source != "baseline",
                    "raw_mode": (
                        "TRANSFER" if admission.raw_experiences else "CURRENT_ONLY"
                    ) if source == "raw" else "",
                    "evidence_digest": bundle.digest,
                    "source_grounded_image_count": len(image_paths),
                    "source_grounded_input_budget": dict(budget_diagnostics),
                    "single_call_shg": True,
                },
            )
            card.evidence_bundle = bundle
            card.evidence_ids = [row.evidence_id for row in bundle.evidence]
            card.skill_ids = list(dict.fromkeys(
                str(row.metadata.get("skill_id") or "")
                for row in bundle.evidence
                if row.evidence_type == "SKILL_APPLICATION"
                and row.metadata.get("skill_id")
            ))
            return card, response

        card, response = request()
        excluded_returned = (
            card.locked_answer is not None
            and card.locked_answer.answer_id in excluded_answer_ids
        )
        if excluded_returned:
            card, _ = request(response)
            card.provenance["source_grounded_constraint_repair_used"] = True
        if (
            card.abstain
            or card.locked_answer is None
            or card.locked_answer.answer_id in excluded_answer_ids
        ):
            return SourceHypothesis(
                source,
                None,
                evidence_bundle=card.evidence_bundle,
                abstain=True,
                diagnostics=["invalid_source_grounded_response_after_one_repair"],
            )
        card.provenance["source_grounded_elapsed_seconds"] = (
            time.perf_counter() - started
        )
        return card

    def _generate_hypotheses(
        self,
        query: InferenceInput,
        admission: Any,
        *,
        audit_feedback: Mapping[str, Any] | None = None,
        excluded_answer_ids: set[str] | None = None,
    ) -> Dict[str, SourceHypothesis]:
        excluded = set(excluded_answer_ids or ())
        raw_payload = self._raw_prompt_payload(admission)
        skill_payload = list(admission.admitted_skills)[:3]
        active_sources = ["baseline", "raw"]
        if skill_payload:
            active_sources.append("skill")
        wave_started = time.perf_counter()
        hypotheses: Dict[str, SourceHypothesis] = {}
        with ThreadPoolExecutor(
            max_workers=min(self.config.concurrency.shg_workers, len(active_sources))
        ) as executor:
            futures = {
                source: executor.submit(
                    self._source_grounded_for_source,
                    source,
                    query,
                    admission,
                    raw_payload=raw_payload,
                    skill_payload=skill_payload,
                    audit_feedback=audit_feedback,
                    excluded_answer_ids=excluded,
                )
                for source in active_sources
            }
            for source in active_sources:
                try:
                    hypotheses[source] = futures[source].result()
                except Exception as error:
                    hypotheses[source] = SourceHypothesis(
                        source,
                        None,
                        abstain=True,
                        diagnostics=[
                            f"source_grounded_error:{type(error).__name__}:{error}"
                        ],
                    )
        wave_elapsed = time.perf_counter() - wave_started
        if "skill" not in hypotheses:
            hypotheses["skill"] = SourceHypothesis(
                "skill", None, abstain=True, diagnostics=["no_admitted_skills"]
            )
        self._last_shg_diagnostics = {
            "active_sources": active_sources,
            "single_call_wave": {
                "barrier_reached": True,
                "elapsed_seconds": wave_elapsed,
                "max_workers": min(self.config.concurrency.shg_workers, len(active_sources)),
            },
            "ccea_started_after_shg_barrier": True,
        }
        return {source: hypotheses[source] for source in ("baseline", "raw", "skill")}

    def _initialize_semantics(self) -> None:
        initialize = getattr(self.adapter.semantics_policy, "initialize", None)
        if callable(initialize):
            initialize()

    def _compile_semantics(
        self,
        query: InferenceInput,
        hypotheses: Mapping[str, SourceHypothesis],
    ) -> SemanticSpec:
        candidate_ids = _answer_ids(hypotheses)
        compiler = getattr(self.adapter.semantics_policy, "compile_semantics", None)
        if callable(compiler):
            return compiler(query, candidate_ids)
        answer_by_id = {
            card.locked_answer.answer_id: card.locked_answer
            for card in hypotheses.values()
            if card.locked_answer is not None
        }
        clauses = {
            candidate_id: [
                OptionClause(
                    f"{candidate_id}:clause:1",
                    candidate_id,
                    answer_by_id[candidate_id].content,
                    ClauseLogic.ATOMIC,
                    0,
                    len(answer_by_id[candidate_id].content),
                )
            ]
            for candidate_id in candidate_ids
        }
        analyzed = self.adapter.semantics_policy.analyze(query)
        try:
            polarity = QueryPolarity(
                str(analyzed.get("query_polarity") or analyzed.get("polarity") or "SELECT_TRUE")
            )
        except ValueError:
            polarity = QueryPolarity.SELECT_TRUE
        return SemanticSpec(
            QuestionSemantics(
                polarity,
                str(analyzed.get("polarity_rule") or "adapter_default"),
            ),
            clauses,
            [],
        )

    def _evaluate_clause_verdicts(
        self,
        query: InferenceInput,
        *,
        candidate_ids: set[str],
        clauses: Mapping[str, list[OptionClause]],
        verdicts: Mapping[str, Any],
        hypotheses: Mapping[str, SourceHypothesis],
        evidence: Sequence[Any],
        semantics: QuestionSemantics,
    ) -> Dict[str, Any]:
        bundles = build_answer_bundles(
            candidate_ids,
            clauses,
            verdicts,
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
                    verdicts,
                    semantics,
                )
            )
            special_ids = set(special_bundles)
            bundles.update(special_bundles)
        invalid_audits = build_invalid_answer_audits(
            query,
            proposed_answers=candidate_ids,
            bundles=bundles,
            clauses=clauses,
            verdicts=verdicts,
            hypotheses=hypotheses,
            evidence=evidence,
            semantics=semantics,
        )
        grounded_invalid_ids = {row.answer for row in invalid_audits}
        return {
            "bundles": bundles,
            "special_ids": special_ids,
            "invalid_audits": invalid_audits,
            "grounded_all_invalid": (
                bool(candidate_ids) and grounded_invalid_ids == candidate_ids
            ),
        }

    def _adjudicate(
        self,
        query: InferenceInput,
        hypotheses: Mapping[str, SourceHypothesis],
        *,
        defer_grounded_all_invalid: bool = False,
    ) -> tuple[CCEADecision, Dict[str, Any]]:
        candidate_ids = _answer_ids(hypotheses)
        if not candidate_ids:
            raise ValueError("CCEA requires at least one locked candidate")
        semantic_spec = self._compile_semantics(query, hypotheses)
        clauses = semantic_spec.clauses
        fusion = self._fuse_evidence(query, hypotheses)
        evidence = fusion.evidence
        clause_mask = CCEAPromptMask.create(query, candidate_ids, clauses, opaque=True)
        ordered_clauses = sorted(
            (clause for rows in clauses.values() for clause in rows),
            key=lambda row: row.clause_id,
        )
        valid_evidence_ids = {row.evidence_id for row in evidence}

        def verify_clause(clause: OptionClause):
            system, prompt = self.prompts.clause_verifier(
                evidence, clause, mask=clause_mask
            )
            input_budget = {
                "clause_id": clause.clause_id,
                "estimated_input_tokens": estimate_text_tokens(prompt),
                "input_token_limit": self.config.input_budgets.clause_verifier,
            }
            input_budget["protected_over_budget"] = (
                input_budget["estimated_input_tokens"]
                > input_budget["input_token_limit"]
            )
            opaque_clause_id = clause_mask.encode_clause(clause.clause_id)
            raw_verdict = self._json(
                system=system,
                prompt=prompt,
                query=query,
                max_tokens=self.config.token_budgets.clause_verifier,
                retry_max_tokens=self.config.token_budgets.clause_verifier_retry,
                required_keys={
                    "clause_id",
                    "truth",
                    "decisive_evidence_ids",
                    "opposing_evidence_ids",
                    "rejected_evidence",
                    "nei_reason",
                },
                image_paths=_media_paths(query),
                response_schema=clause_verdict_schema(
                    opaque_clause_id,
                    [row.evidence_id for row in evidence],
                ),
                sampling_role="clause_verifier",
            )
            decoded = clause_mask.decode_clause_verdict(raw_verdict)
            return parse_clause_verdict(
                decoded,
                clause_id=clause.clause_id,
                evidence_ids=valid_evidence_ids,
            ), input_budget

        verdicts: Dict[str, Any] = {}
        clause_input_budgets: list[Dict[str, Any]] = []
        with ThreadPoolExecutor(
            max_workers=min(
                self.config.concurrency.max_inflight_vlm_calls,
                max(1, len(ordered_clauses)),
            )
        ) as executor:
            futures = {
                clause.clause_id: executor.submit(verify_clause, clause)
                for clause in ordered_clauses
            }
            for clause in ordered_clauses:
                verdict, input_budget = futures[clause.clause_id].result()
                verdicts[clause.clause_id] = verdict
                clause_input_budgets.append(input_budget)
        semantics = semantic_spec.question
        evaluation = self._evaluate_clause_verdicts(
            query,
            candidate_ids=candidate_ids,
            clauses=clauses,
            verdicts=verdicts,
            hypotheses=hypotheses,
            evidence=evidence,
            semantics=semantics,
        )
        bundles = evaluation["bundles"]
        special_ids = evaluation["special_ids"]
        invalid_audits = evaluation["invalid_audits"]
        grounded_all_invalid = evaluation["grounded_all_invalid"]
        decision = select_by_evidence(
            bundles,
            proposed_answers=candidate_ids,
            special_candidate_ids=special_ids,
        )
        if grounded_all_invalid and defer_grounded_all_invalid:
            decision.diagnostics["audit_retry_required"] = True
        elif decision.diagnostics.get("needs_contrastive"):
            system, prompt = self.prompts.compare(
                decision.tied_answers,
                clauses,
                evidence,
                verdicts,
                bundles,
                forced=False,
                mask=clause_mask,
            )
            contrastive = self._json(
                system=system,
                prompt=prompt,
                query=query,
                max_tokens=self.config.token_budgets.contrastive,
                retry_max_tokens=self.config.token_budgets.contrastive_retry,
                required_keys={"winner"},
                image_paths=(),
                sampling_role="contrastive",
            )
            decision = run_contrastive_tie(
                decision, clause_mask.decode_winner(contrastive)
            )
        if (
            not (grounded_all_invalid and defer_grounded_all_invalid)
            and decision.status is DecisionStatus.UNRESOLVED
            and decision.tied_answers
        ):
            system, prompt = self.prompts.compare(
                decision.tied_answers,
                clauses,
                evidence,
                verdicts,
                bundles,
                forced=True,
                mask=clause_mask,
            )
            forced = self._json(
                system=system,
                prompt=prompt,
                query=query,
                max_tokens=self.config.token_budgets.strict,
                retry_max_tokens=self.config.token_budgets.strict_retry,
                required_keys={"winner"},
                image_paths=(),
                sampling_role="strict",
            )
            decision = run_forced_choice(
                decision, clause_mask.decode_winner(forced)
            )
        if not defer_grounded_all_invalid and decision.final_answer is None:
            raise ValueError("strict forced choice did not return a locked candidate")
        return decision, {
            "semantic_spec": semantic_spec,
            "clauses": clauses,
            "clause_prompt_mask": {
                "opaque": clause_mask.opaque,
                "clause_aliases": dict(clause_mask.clause_aliases),
            },
            "evidence_proposals": [
                {
                    "id": row.proposal_id,
                    "text": row.text,
                    "dimension": row.dimension,
                    "evidence_type": row.evidence_type,
                    "source": row.source,
                    "source_evidence_id": row.source_evidence_id,
                }
                for row in collect_evidence_proposals(query.sample_id, hypotheses)
            ],
            "evidence_fusion_plan": fusion.fusion_plan,
            "evidence_fusion_map": fusion.fusion_map,
            "evidence_fusion_diagnostics": fusion.diagnostics,
            "atomic_evidence": evidence,
            "clause_verdicts": verdicts,
            "clause_verifier_input_budget": {
                "independent_call_count": len(ordered_clauses),
                "max_workers": min(
                    self.config.concurrency.max_inflight_vlm_calls,
                    max(1, len(ordered_clauses)),
                ),
                "calls": clause_input_budgets,
            },
            "bundles": bundles,
            "invalid_audits": invalid_audits,
            "grounded_all_invalid": grounded_all_invalid,
        }

    @staticmethod
    def _admission_payload(admission: Any) -> Dict[str, Any]:
        return {
            "raw_experiences": [row.to_dict() for row in admission.raw_experiences],
            "admitted_skills": list(admission.admitted_skills),
            "audits": dict(admission.audits),
            "diagnostics": dict(admission.diagnostics),
        }

    @staticmethod
    def _audit_feedback(
        audits: Sequence[InvalidAnswerAudit],
    ) -> Dict[str, Any]:
        failed_clauses = []
        missing_dimensions = []
        for audit in audits:
            for clause in audit.failed_clauses:
                span = str(clause.get("source_span") or "").strip()
                if span and span not in failed_clauses:
                    failed_clauses.append(span)
            for dimension in audit.missing_evidence_dimensions:
                if dimension and dimension not in missing_dimensions:
                    missing_dimensions.append(dimension)
        return {
            "failed_clauses": failed_clauses,
            "missing_evidence_dimensions": missing_dimensions,
        }

    def run_problem(
        self,
        problem: ProblemInstance,
        *,
        initial_hypotheses: Mapping[str, SourceHypothesis] | None = None,
        initial_admission: Mapping[str, Any] | None = None,
    ) -> AHAResult:
        self._initialize_semantics()
        query = problem.to_inference_input()
        excluded_answers: set[str] = set()
        invalid_audits: list[InvalidAnswerAudit] = []
        round_records: list[AuditRoundRecord] = []
        decision: CCEADecision | None = None
        adjudication: Dict[str, Any] = {}
        hypotheses: Dict[str, SourceHypothesis] = {}
        admission_payload: Dict[str, Any] = {}

        for round_index in range(1, self.config.max_audit_rounds + 1):
            terminal_round = round_index == self.config.max_audit_rounds
            ea_feedback = self._audit_feedback(invalid_audits)
            if round_index == 1 and initial_hypotheses is not None:
                hypotheses = dict(initial_hypotheses)
                admission_payload = dict(initial_admission or {})
                admission_payload["frozen_first_round_hypotheses"] = True
                admission_payload["audit_feedback"] = {}
            else:
                admission = run_experience_admission(
                    query,
                    policy=self.adapter.admission_policy,
                    raw_experiences=self.experience_store.list_for(query),
                    skill_records=self.skill_store.list_for(query),
                    audit_feedback=ea_feedback,
                    max_workers=self.config.concurrency.ea_workers,
                )
                admission_payload = self._admission_payload(admission)
                admission_payload["audit_feedback"] = ea_feedback
                shg_feedback = dict(ea_feedback)
                shg_feedback["invalidity_audits"] = [
                    asdict(audit) for audit in invalid_audits
                ]
                hypotheses = self._generate_hypotheses(
                    query,
                    admission,
                    audit_feedback=shg_feedback,
                    excluded_answer_ids=excluded_answers,
                )
                admission_payload["shg_parallel"] = dict(
                    getattr(self, "_last_shg_diagnostics", {})
                )
            proposed_answers = _answer_ids(hypotheses)
            if not proposed_answers:
                raise ValueError("all SHG sources abstained after audit feedback")
            untried_answers = {
                option.option_id for option in query.options
            } - excluded_answers - proposed_answers
            can_retry = not terminal_round and bool(untried_answers)
            decision, adjudication = self._adjudicate(
                query,
                hypotheses,
                defer_grounded_all_invalid=can_retry,
            )
            current_audits = list(adjudication.get("invalid_audits", []))
            retry_triggered = bool(
                can_retry
                and adjudication.get("grounded_all_invalid")
                and current_audits
            )
            termination_reason = (
                "grounded_all_invalid_retry"
                if retry_triggered
                else "strict_terminal_round"
                if terminal_round
                else "evidence_or_strict_decision"
            )
            round_records.append(AuditRoundRecord(
                round_index=round_index,
                excluded_answers=sorted(excluded_answers),
                hypotheses=hypotheses,
                bundle_statuses={
                    answer: bundle.status
                    for answer, bundle in adjudication.get("bundles", {}).items()
                },
                retry_triggered=retry_triggered,
                termination_reason=termination_reason,
                admission=admission_payload,
                invalid_audits=current_audits,
            ))
            if not retry_triggered:
                break
            invalid_audits = current_audits
            excluded_answers.update(audit.answer for audit in current_audits)

        if decision is None or decision.final_answer is None:
            raise ValueError("audit loop ended without a strict final answer")
        adjudication["audit_rounds"] = round_records
        adjudication["audit_loop"] = {
            "round_count": len(round_records),
            "retry_triggered": len(round_records) > 1,
            "excluded_answers": sorted(excluded_answers),
            "termination_reason": round_records[-1].termination_reason,
        }
        result = AHAResult(
            sample_id=problem.sample_id,
            gold_answer=problem.gold_answer,
            hypotheses=hypotheses,
            decision=decision,
            admission=admission_payload,
            adjudication=adjudication,
        )
        self.artifact_writer.write_trace(result.to_dict())
        return result

    def build_report(self, results: Sequence[AHAResult]) -> Dict[str, Any]:
        report = summarize_results(results, adapter=self.adapter)
        report.update({
            "aha_version": AHA_VERSION,
            "ccea_version": CCEA_VERSION,
            "adapter": self.adapter.identity,
            "sampling_parameters": self.config.sampling.to_dict(),
            "input_budgets": asdict(self.config.input_budgets),
            "token_budgets": asdict(self.config.token_budgets),
            "concurrency": asdict(self.config.concurrency),
            "llm_calls": self.client.call_stats(),
        })
        return report

    def run(self, problems: Sequence[ProblemInstance]) -> Dict[str, Any]:
        results = [self.run_problem(problem) for problem in problems]
        report = self.build_report(results)
        self.artifact_writer.write_report(report)
        return report
