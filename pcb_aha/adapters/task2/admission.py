"""Task 2 experience-admission policy."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from copy import deepcopy
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from pcb_aha.contracts import (
    AdmissionMode,
    AdmittedExperience,
    ExperienceRecord,
    FailureBoundaryStatus,
    GateDecision,
    InferenceInput,
    TransferCriterion,
    TransferMatch,
)
from .contracts import (
    FilteredVisualCase,
    RawExperienceAudit,
    SkillAdmissionAudit,
    SkillKind,
)
from .prompts import raw_transfer_audit_prompt, skill_gate_prompt


class Task2AdmissionPolicy:
    """Frozen v4.2 admission behavior scoped to PCB-Bench Task 2."""

    def __init__(self) -> None:
        self._runtime_client = None
        self._runtime_config = None

    def bind_runtime(self, client: Any, config: Any) -> None:
        self._runtime_client = client
        self._runtime_config = config

    @staticmethod
    def _response_payload(response: Any) -> Dict[str, Any]:
        payload = response.payload if hasattr(response, "payload") else response
        if not isinstance(payload, dict):
            raise ValueError("Task2 gate response must be a JSON object")
        return payload

    def admit_skills(
        self,
        query: InferenceInput,
        skills: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        if self._runtime_client is None or self._runtime_config is None or not skills:
            return {"admitted": [], "audits": {}, "diagnostics": {}}
        options = [(option.option_id, option.content) for option in query.options]
        signature = dict(query.metadata.get("visual_signature") or {})
        retrieved = self.retrieve_skill_cards(
            {"skills": [dict(row) for row in skills]},
            signature,
            top_k=self._runtime_config.skill_retrieval_top_k,
            question=query.question,
            options=options,
        )
        if not retrieved:
            return {"admitted": [], "audits": {}, "diagnostics": {}}
        prompt = skill_gate_prompt(query.question, options, signature, retrieved)
        response = self._runtime_client.generate_json(
            prompt=prompt,
            repair_prompt=prompt + "\nReturn one compact JSON object only.",
            system=(
                "You are a PCB external-memory safety gate. Audit applicability "
                "without answering the question. Return only JSON."
            ),
            image_paths=[asset.uri for asset in query.media_assets],
            max_tokens=self._runtime_config.token_budgets.gate,
            required_keys={"gate_results"},
        )
        audits = self.parse_skill_gate_audits(
            self._response_payload(response), retrieved
        )
        admitted_audits = self.select_skills_with_forced(
            audits, limit=self._runtime_config.max_admitted_skills
        )
        admitted = self.prepare_admitted_skill_cards(
            retrieved, admitted_audits, signature
        )
        admitted_ids = {row.skill_id for row in admitted_audits}
        return {
            "admitted": admitted,
            "audits": {
                "admitted": [asdict(row) for row in admitted_audits],
                "rejected_count": sum(
                    row.skill_id not in admitted_ids for row in audits
                ),
            },
            "diagnostics": {"retrieved_count": len(retrieved)},
        }

    def admit_for_inference(
        self,
        query: InferenceInput,
        experiences: Sequence[ExperienceRecord],
    ) -> Sequence[AdmittedExperience]:
        ranked = list(self.admit(query, experiences))
        if not ranked:
            return ()
        selected = ranked[0]
        experience = selected.experience
        historical = experience.problem
        case = {
            "sample_id": historical.sample_id,
            "image_path": next(
                (asset.uri for asset in historical.media_assets), ""
            ),
            "question": historical.question,
            "options": [
                (option.option_id, option.content) for option in historical.options
            ],
            "answer": experience.answer.answer_id,
            "visual_signature": dict(
                historical.metadata.get("visual_signature") or {}
            ),
            "retrieval": {
                criterion.name: criterion.score for criterion in selected.criteria
            },
        }
        if self._runtime_client is None or self._runtime_config is None:
            audit = {
                "same_question_intent": "partial",
                "same_visual_pattern": "partial",
                "same_option_semantics": "partial",
                "transfer_decision": "fallback",
                "reason": "runtime gate unavailable",
            }
        else:
            options = [(option.option_id, option.content) for option in query.options]
            prompt = raw_transfer_audit_prompt(query.question, options, case)
            response = self._runtime_client.generate_json(
                prompt=prompt,
                repair_prompt=prompt + "\nReturn one compact JSON object only.",
                system=(
                    "You are a PCB external-memory safety gate. Audit applicability "
                    "without answering the question. Return only JSON."
                ),
                image_paths=[asset.uri for asset in query.media_assets]
                + [asset.uri for asset in historical.media_assets],
                max_tokens=self._runtime_config.token_budgets.gate,
                required_keys={
                    "same_question_intent",
                    "same_visual_pattern",
                    "same_option_semantics",
                    "transfer_decision",
                },
            )
            audit = self._response_payload(response)
        filtered = self.filter_visual_case(case, audit)
        metadata = dict(selected.metadata)
        metadata.update(
            {
                "prompt_payload": asdict(filtered),
                "raw_transfer_audit": dict(audit),
            }
        )
        return (
            AdmittedExperience(
                experience=selected.experience,
                criteria=selected.criteria,
                score=selected.score,
                metadata=metadata,
            ),
        )

    @staticmethod
    def normalize_skill_text(value: Any) -> str:
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False, sort_keys=True)
        return re.sub(r"\s+", " ", str(value or "").strip().lower())

    def infer_question_intent(self, question: str, options: Any = None) -> str:
        question_text = self.normalize_skill_text(question)
        option_rows = options if isinstance(options, (list, tuple)) else []
        option_texts = [
            self.normalize_skill_text(
                row[1] if isinstance(row, (list, tuple)) and len(row) >= 2 else row
            )
            for row in option_rows
        ]
        if any(term in question_text for term in ("routing", "trace", "wiring", "route")):
            return "routing"
        if any(term in question_text for term in (
            "application", "used for", "use for", "function", "purpose",
            "operating frequency", "common frequency", "most likely frequency",
        )):
            return "application_function"
        if any(term in question_text for term in (
            "which category", "what category", "belong to", "which type of component",
            "what type of component", "name of this series", "which package type",
        )):
            return "component_family"
        relational_terms = (
            "left", "right", "upper", "lower", "top", "bottom", "symmetr",
            "relative", "relation", "connect", "same number", "different number",
            "difference", "compared to", "between", "surround", "opposite",
        )
        if any(term in question_text for term in relational_terms):
            return "relational_structure"
        if sum(any(term in text for term in relational_terms) for text in option_texts) >= 2:
            return "relational_structure"
        return "package_recognition"

    @staticmethod
    def _validation_completeness(row: Dict[str, Any]) -> Tuple[int, int, float]:
        validation = row.get("validation", {}) if isinstance(row, dict) else {}
        if not isinstance(validation, dict):
            validation = {}
        populated = sum(value not in (None, "", [], {}) for value in validation.values())
        heldout = int(validation.get("heldout_samples") or len(validation.get("heldout_ids", [])))
        accuracy = float(validation.get("skill_answer_accuracy") or 0.0)
        return populated, heldout, accuracy

    def deduplicate_skill_cards(self, rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        by_id: Dict[str, Tuple[int, Dict[str, Any]]] = {}
        order: List[str] = []
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            skill_id = str(row.get("skill_id") or "").strip()
            if not skill_id:
                continue
            if skill_id not in by_id:
                order.append(skill_id)
                by_id[skill_id] = (index, row)
            elif self._validation_completeness(row) > self._validation_completeness(by_id[skill_id][1]):
                by_id[skill_id] = (index, row)
        output: List[Dict[str, Any]] = []
        seen_procedures = set()
        seen_concepts = set()
        for skill_id in order:
            row = by_id[skill_id][1]
            metadata = row.get("metadata", {}) if isinstance(row.get("metadata"), dict) else {}
            procedure = self.normalize_skill_text(
                metadata.get("visual_operation") or metadata.get("reasoning_template")
            )
            concept = self.normalize_skill_text(metadata.get("intermediate_concept"))
            if procedure and procedure in seen_procedures:
                continue
            if concept and concept in seen_concepts:
                continue
            output.append(row)
            if procedure:
                seen_procedures.add(procedure)
            if concept:
                seen_concepts.add(concept)
        return output

    @staticmethod
    def duplicate_skill_id_count(rows: Iterable[Dict[str, Any]]) -> int:
        identifiers = [str(row.get("skill_id") or "") for row in rows if isinstance(row, dict)]
        return len(identifiers) - len(set(identifiers))

    @staticmethod
    def _match(value: Any) -> TransferMatch:
        try:
            return TransferMatch(str(value or "partial").lower())
        except ValueError:
            return TransferMatch.PARTIAL

    def filter_visual_case(
        self, case: Dict[str, Any], audit_payload: Dict[str, Any]
    ) -> FilteredVisualCase:
        audit = RawExperienceAudit(
            self._match(audit_payload.get("same_question_intent")),
            self._match(audit_payload.get("same_visual_pattern")),
            self._match(audit_payload.get("same_option_semantics")),
            str(audit_payload.get("transfer_decision") or "fallback").lower(),
            str(audit_payload.get("reason") or ""),
        )
        statuses = {
            "historical_question": audit.same_question_intent,
            "visual_pattern": audit.same_visual_pattern,
            "historical_options": audit.same_option_semantics,
        }
        used = audit.transfer_decision == "use" and TransferMatch.NO not in statuses.values()
        blocked = [name for name, status in statuses.items() if status is TransferMatch.NO]
        partial = [name for name, status in statuses.items() if status is TransferMatch.PARTIAL]
        return FilteredVisualCase(
            sample_id=str(case.get("sample_id") or ""),
            image_path=str(case.get("image_path") or ""),
            historical_question=(
                case.get("question")
                if used and audit.same_question_intent is not TransferMatch.NO
                else None
            ),
            historical_options=(
                case.get("options")
                if used and audit.same_option_semantics is not TransferMatch.NO
                else None
            ),
            historical_answer=(
                str(case.get("answer"))
                if used and case.get("answer") is not None
                else None
            ),
            visual_signature=(
                case.get("visual_signature")
                if isinstance(case.get("visual_signature"), dict)
                else {}
            ),
            retrieval=(
                case.get("retrieval") if isinstance(case.get("retrieval"), dict) else {}
            ),
            raw_transfer_used=used,
            blocked_fields=blocked,
            partial_fields=partial,
        )

    @staticmethod
    def select_diverse_skills(
        audits: Iterable[SkillAdmissionAudit], *, limit: int
    ) -> List[SkillAdmissionAudit]:
        eligible = [
            row for row in audits
            if row.gate_decision is not GateDecision.REJECT
            and row.failure_boundary_status is not FailureBoundaryStatus.TRIGGERED
            and row.question_relevance != "no"
            and row.option_mapping_possible != "no"
        ]
        selected: List[SkillAdmissionAudit] = []
        covered = set()
        while eligible and len(selected) < limit:
            def rank(row: SkillAdmissionAudit):
                priority = 2 if row.gate_decision is GateDecision.APPLICABLE else 1
                relevance = 2 if row.question_relevance == "yes" else 1
                evidence = 2 if row.required_evidence_present == "yes" else 1
                novelty = len(set(row.matched_visual_fields) - covered)
                return priority, relevance, evidence, novelty, row.schema_match_score

            winner = max(eligible, key=rank)
            eligible.remove(winner)
            winner.admission_mode = AdmissionMode.NORMAL
            selected.append(winner)
            covered.update(winner.matched_visual_fields)
        return selected

    @staticmethod
    def _ternary_points(value: str, *, yes: int) -> int:
        normalized = str(value or "").lower()
        return yes if normalized == "yes" else 1 if normalized == "partial" else 0

    def forced_admission_score(self, audit: SkillAdmissionAudit) -> int:
        conflicts = len(audit.violated_failure_boundaries)
        if audit.failure_boundary_status is FailureBoundaryStatus.TRIGGERED and not conflicts:
            conflicts = 1
        return (
            self._ternary_points(audit.question_relevance, yes=3)
            + self._ternary_points(audit.option_mapping_possible, yes=3)
            + self._ternary_points(audit.required_evidence_present, yes=2)
            + self._ternary_points(audit.visual_pattern_match, yes=2)
            - 3 * conflicts
        )

    def select_skills_with_forced(
        self, audits: Iterable[SkillAdmissionAudit], *, limit: int
    ) -> List[SkillAdmissionAudit]:
        rows = list(audits)
        decision_rows = [
            row for row in rows if row.skill_kind is SkillKind.DECISION_PROGRAM
        ]
        primitive_rows = [
            row for row in rows if row.skill_kind is SkillKind.VISUAL_PRIMITIVE
        ]
        selected_decisions = self.select_diverse_skills(decision_rows, limit=1)
        if selected_decisions:
            selected_primitives = self.select_diverse_skills(
                primitive_rows, limit=max(0, min(2, limit - 1)),
            )
            return selected_decisions + selected_primitives
        if not decision_rows:
            return []
        for row in decision_rows:
            row.forced_score = self.forced_admission_score(row)
        winner = min(
            decision_rows,
            key=lambda row: (
                -row.forced_score,
                -row.schema_match_score,
                row.retrieval_rank,
                row.skill_id,
            ),
        )
        winner.admission_mode = AdmissionMode.FORCED
        winner.forced_reason = "no_normally_admissible_skill"
        selected_primitives = self.select_diverse_skills(
            primitive_rows, limit=max(0, min(2, limit - 1)),
        )
        return [winner] + selected_primitives

    @staticmethod
    def _tokens(value: Any) -> set:
        text = (
            json.dumps(value, ensure_ascii=False)
            if isinstance(value, (dict, list))
            else str(value or "")
        )
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    def similarity(self, left: Any, right: Any) -> float:
        left_tokens, right_tokens = self._tokens(left), self._tokens(right)
        return (
            len(left_tokens & right_tokens) / len(left_tokens | right_tokens)
            if left_tokens and right_tokens
            else 0.0
        )

    def retrieve_visual_case(
        self,
        current: Any,
        train_samples: Sequence[Any],
        signatures: Mapping[str, Dict[str, Any]],
    ) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
        best = None
        current_signature = signatures.get(current.sample_id, {})
        current_image = getattr(current, "image_path", None) or next(
            (asset.uri for asset in getattr(current, "media_assets", ())), ""
        )
        current_options = [
            (option.option_id, option.content) for option in current.options
        ] if current.options and not isinstance(current.options[0], (list, tuple)) else current.options
        for sample in train_samples:
            sample_image = getattr(sample, "image_path", None) or next(
                (asset.uri for asset in getattr(sample, "media_assets", ())), ""
            )
            if sample_image == current_image:
                continue
            visual = self.similarity(current_signature, signatures.get(sample.sample_id, {}))
            intent = self.similarity(current.question, sample.question)
            sample_options = [
                (option.option_id, option.content) for option in sample.options
            ] if sample.options and not isinstance(sample.options[0], (list, tuple)) else sample.options
            option_match = self.similarity(current_options, sample_options)
            score = 0.65 * visual + 0.25 * intent + 0.10 * option_match
            if best is None or score > best[0]:
                best = (score, sample, visual, intent, option_match)
        if best is None:
            return None, None
        score, sample, visual, intent, option_match = best
        return sample, {
            "sample_id": sample.sample_id,
            "image_path": getattr(sample, "image_path", None) or next(
                (asset.uri for asset in getattr(sample, "media_assets", ())), ""
            ),
            "question": sample.question,
            "options": [
                (option.option_id, option.content) for option in sample.options
            ] if sample.options and not isinstance(sample.options[0], (list, tuple)) else sample.options,
            "answer": (
                sample.gold_answer.answer_id
                if getattr(sample, "gold_answer", None) is not None
                else getattr(sample, "answer", None)
            ),
            "visual_signature": signatures.get(sample.sample_id, {}),
            "retrieval": {
                "score": score,
                "visual": visual,
                "intent": intent,
                "options": option_match,
            },
        }

    @staticmethod
    def _task2_skill_kind(value: Any) -> SkillKind:
        try:
            return SkillKind(str(value or "VISUAL_PRIMITIVE").upper())
        except ValueError:
            return SkillKind.VISUAL_PRIMITIVE

    def retrieve_skill_cards(
        self,
        bank_payload: Dict[str, Any],
        signature: Dict[str, Any],
        *,
        top_k: int,
        question: str = "",
        options: Any = None,
    ) -> List[Dict[str, Any]]:
        raw_skills = bank_payload.get("skills", []) if isinstance(bank_payload, dict) else []
        skills = self.deduplicate_skill_cards(raw_skills)
        ranked = {kind: [] for kind in SkillKind}
        current_intent = self.infer_question_intent(question, options)
        for skill in skills:
            metadata = skill.get("metadata", {}) if isinstance(skill, dict) else {}
            kind = self._task2_skill_kind(
                metadata.get("skill_kind") or skill.get("skill_kind")
            )
            pattern = metadata.get("visual_pattern", {})
            visual_score = self.similarity(signature, pattern)
            skill_intent = str(metadata.get("question_intent") or metadata.get("intent") or "")
            intent_score = (
                1.0
                if skill_intent == current_intent
                else self.similarity(question, skill_intent)
            )
            option_score = self.similarity(
                options,
                {
                    "intermediate_concept": metadata.get("intermediate_concept"),
                    "option_mapping_schema": metadata.get("option_mapping_schema"),
                    "option_semantics": metadata.get("option_semantics"),
                },
            )
            if kind is SkillKind.DECISION_PROGRAM:
                retrieval_score = (
                    0.50 * intent_score + 0.30 * option_score + 0.20 * visual_score
                )
            else:
                retrieval_score = (
                    0.65 * visual_score + 0.20 * intent_score + 0.15 * option_score
                )
            validation = (
                skill.get("validation", {})
                if isinstance(skill.get("validation"), dict)
                else {}
            )
            heldout = int(
                validation.get("heldout_samples")
                or len(validation.get("heldout_ids", []))
            )
            coverage = len(self._tokens(pattern) & self._tokens(signature))
            ranked[kind].append((
                retrieval_score,
                heldout,
                coverage,
                visual_score,
                intent_score,
                option_score,
                skill,
            ))
        for values in ranked.values():
            values.sort(
                key=lambda row: (
                    -row[0], -row[1], -row[2], str(row[6].get("skill_id") or "")
                )
            )

        decision_quota = min(3, (top_k + 1) // 2)
        primitive_quota = min(3, max(0, top_k - decision_quota))
        chosen = (
            [
                (SkillKind.DECISION_PROGRAM, row)
                for row in ranked[SkillKind.DECISION_PROGRAM][:decision_quota]
            ]
            + [
                (SkillKind.VISUAL_PRIMITIVE, row)
                for row in ranked[SkillKind.VISUAL_PRIMITIVE][:primitive_quota]
            ]
        )
        output = []
        for rank, (kind, row) in enumerate(chosen, 1):
            score, _, _, visual_score, intent_score, option_score, skill = row
            metadata = skill.get("metadata", {})
            output.append({
                "skill_id": skill.get("skill_id"),
                "schema_match_score": visual_score,
                "retrieval_score": score,
                "retrieval_rank": rank,
                "intent_match_score": intent_score,
                "option_match_score": option_score,
                "skill_kind": kind.value,
                "question_intent": (
                    metadata.get("question_intent") or metadata.get("intent")
                ),
                "primitive_type": (
                    metadata.get("primitive_type") or metadata.get("skill_view")
                ),
                "visual_pattern": metadata.get("visual_pattern", {}),
                "input_requirements": (
                    metadata.get("input_requirements")
                    or metadata.get("applicability_conditions", [])
                ),
                "visual_operation": (
                    metadata.get("visual_operation")
                    or metadata.get("reasoning_template", [])
                ),
                "intermediate_concept": metadata.get("intermediate_concept", ""),
                "option_conditioned": bool(metadata.get("option_conditioned")),
                "option_semantics": metadata.get("option_semantics", ""),
                "hard_negative_boundaries": (
                    metadata.get("hard_negative_boundaries")
                    or metadata.get("failure_boundary", [])
                ),
                "option_mapping_schema": metadata.get(
                    "option_mapping_schema",
                    "map the intermediate concept to current option semantics",
                ),
            })
        return output

    @staticmethod
    def prepare_admitted_skill_cards(
        retrieved: List[Dict[str, Any]],
        admitted_audits: List[SkillAdmissionAudit],
        current_signature: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        by_id = {str(card.get("skill_id") or ""): card for card in retrieved}
        output: List[Dict[str, Any]] = []
        for audit in admitted_audits:
            card = by_id.get(audit.skill_id)
            if card is None:
                continue
            if audit.admission_mode is AdmissionMode.FORCED:
                primitive_type = str(card.get("primitive_type") or "")
                output.append({
                    "skill_id": audit.skill_id,
                    "skill_kind": audit.skill_kind.value,
                    "admission_mode": AdmissionMode.FORCED.value,
                    "matched_visual_pattern": {
                        field: current_signature.get(field)
                        for field in audit.matched_visual_fields
                        if current_signature.get(field) not in (None, "", "unknown", [])
                    },
                    "visual_operation": deepcopy(card.get("visual_operation")),
                    "intermediate_concept": (
                        ""
                        if primitive_type in {"component_identity", "application_mapping"}
                        else card.get("intermediate_concept", "")
                    ),
                    "matched_visual_fields": list(audit.matched_visual_fields),
                    "missing_required_fields": list(audit.missing_required_fields),
                    "violated_failure_boundaries": list(
                        audit.violated_failure_boundaries
                    ),
                })
                continue
            normal = deepcopy(card)
            normal["admission_mode"] = AdmissionMode.NORMAL.value
            output.append(normal)
        return output

    def parse_skill_gate_audits(
        self, payload: Dict[str, Any], retrieved: List[Dict[str, Any]]
    ) -> List[SkillAdmissionAudit]:
        raw_rows = payload.get("gate_results", []) if isinstance(payload, dict) else []
        by_id = {
            str(row.get("skill_id")): row
            for row in raw_rows
            if isinstance(row, dict)
        }
        audits = []
        for card in retrieved:
            skill_id = str(card.get("skill_id") or "")
            raw = by_id.get(skill_id, {})
            try:
                decision = GateDecision(
                    str(raw.get("gate_decision") or "UNCERTAIN").upper()
                )
            except ValueError:
                decision = GateDecision.UNCERTAIN
            try:
                boundary = FailureBoundaryStatus(
                    str(raw.get("failure_boundary_status") or "UNKNOWN").upper()
                )
            except ValueError:
                boundary = FailureBoundaryStatus.UNKNOWN
            if boundary is FailureBoundaryStatus.TRIGGERED:
                decision = GateDecision.REJECT
            audits.append(SkillAdmissionAudit(
                skill_id=skill_id,
                gate_decision=decision,
                failure_boundary_status=boundary,
                matched_visual_fields=[
                    str(item) for item in raw.get("matched_visual_fields", [])
                ],
                question_relevance=str(
                    raw.get("question_relevance") or "partial"
                ).lower(),
                required_evidence_present=str(
                    raw.get("required_evidence_present") or "partial"
                ).lower(),
                schema_match_score=float(card.get("schema_match_score") or 0.0),
                option_mapping_possible=str(
                    raw.get("option_mapping_possible") or "partial"
                ).lower(),
                gate_reason=str(raw.get("gate_reason") or ""),
                visual_pattern_match=str(
                    raw.get("visual_pattern_match") or "partial"
                ).lower(),
                missing_required_fields=[
                    str(item) for item in raw.get("missing_required_fields", [])
                ],
                violated_failure_boundaries=[
                    str(item)
                    for item in raw.get("violated_failure_boundaries", [])
                ],
                retrieval_rank=int(card.get("retrieval_rank") or 0),
                skill_kind=self._task2_skill_kind(card.get("skill_kind")),
            ))
        return audits

    def admit(
        self,
        query: InferenceInput,
        experiences: Sequence[ExperienceRecord],
    ) -> Sequence[AdmittedExperience]:
        query_signature = query.metadata.get("visual_signature", {})
        ranked = []
        for index, experience in enumerate(experiences):
            experience_signature = experience.problem.metadata.get("visual_signature", {})
            visual = self.similarity(query_signature, experience_signature)
            intent = self.similarity(query.question, experience.problem.question)
            option_match = self.similarity(query.options, experience.problem.options)
            score = 0.65 * visual + 0.25 * intent + 0.10 * option_match
            criteria = (
                TransferCriterion("visual_similarity", visual),
                TransferCriterion("intent_similarity", intent),
                TransferCriterion("option_similarity", option_match),
            )
            ranked.append((
                -score,
                index,
                AdmittedExperience(
                    experience=experience,
                    criteria=criteria,
                    score=score,
                    metadata={"admission_policy": "task2_v4.2_similarity"},
                ),
            ))
        ranked.sort(key=lambda row: (row[0], row[1]))
        return [row[2] for row in ranked]
