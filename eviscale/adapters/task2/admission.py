"""Task 2 experience-admission policy."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from eviscale.budgeting import ea_gate_output_tokens, estimate_text_tokens
from eviscale.contracts import (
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
        *,
        audit_feedback: Optional[Mapping[str, Any]] = None,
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
            audit_feedback=audit_feedback,
        )
        if not retrieved:
            return {"admitted": [], "audits": {}, "diagnostics": {}}
        dropped_for_budget = []
        prompt = skill_gate_prompt(query.question, options, signature, retrieved, audit_feedback)
        while len(retrieved) > 1 and estimate_text_tokens(prompt) > self._runtime_config.input_budgets.ea_gate:
            dropped_for_budget.append(str(retrieved[-1].get("skill_id") or ""))
            retrieved = retrieved[:-1]
            prompt = skill_gate_prompt(
                query.question, options, signature, retrieved, audit_feedback
            )
        response = self._runtime_client.generate_json(
            prompt=prompt,
            repair_prompt=prompt + "\nReturn one compact JSON object only.",
            system=(
                "You are a PCB external-memory safety gate. Audit applicability "
                "without answering the question. Return only JSON."
            ),
            image_paths=[asset.uri for asset in query.media_assets],
            max_tokens=ea_gate_output_tokens(len(retrieved)),
            retry_max_tokens=self._runtime_config.token_budgets.gate_retry,
            required_keys={"gate_results"},
            **self._runtime_config.sampling.for_role("ea_gate").to_kwargs(),
        )
        audits = self.parse_skill_gate_audits(
            self._response_payload(response), retrieved
        )
        admitted_audits = self.select_diverse_skills(
            audits, limit=min(3, self._runtime_config.max_admitted_skills)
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
            "diagnostics": {
                "question_intent": self.infer_question_intent(query.question, options),
                "retrieved_count": len(retrieved),
                "retrieved_skill_ids": [str(row.get("skill_id") or "") for row in retrieved],
                "gate_decision_counts": {
                    decision.value: sum(row.gate_decision is decision for row in audits)
                    for decision in GateDecision
                },
                "admitted_count": len(admitted),
                "admitted_skill_ids": [str(row.get("skill_id") or "") for row in admitted],
                "skill_abstained": not admitted,
                "duplicate_skill_id_count": self.duplicate_skill_id_count(skills),
                "audit_feedback_applied": bool(audit_feedback),
                "budget_dropped_skill_ids": dropped_for_budget,
                "gate_input_budget": {
                    "estimated_tokens": estimate_text_tokens(prompt),
                    "limit": self._runtime_config.input_budgets.ea_gate,
                    "protected_over_budget": (
                        estimate_text_tokens(prompt)
                        > self._runtime_config.input_budgets.ea_gate
                    ),
                },
            },
        }

    @staticmethod
    def _raw_case(selected: AdmittedExperience) -> Dict[str, Any]:
        experience = selected.experience
        historical = experience.problem
        return {
            "sample_id": historical.sample_id,
            "image_path": next((asset.uri for asset in historical.media_assets), ""),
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

    def _audit_raw_candidate(
        self,
        query: InferenceInput,
        selected: AdmittedExperience,
        case: Dict[str, Any],
        audit_feedback: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        if self._runtime_client is None or self._runtime_config is None:
            return {
                "same_question_intent": "partial",
                "same_visual_pattern": "partial",
                "same_option_semantics": "partial",
                "transfer_decision": "fallback",
                "reason": "runtime gate unavailable",
            }
        options = [(option.option_id, option.content) for option in query.options]
        prompt = raw_transfer_audit_prompt(
            query.question, options, case, audit_feedback
        )
        response = self._runtime_client.generate_json(
            prompt=prompt,
            repair_prompt=prompt + "\nReturn one compact JSON object only.",
            system=(
                "You are a PCB external-memory safety gate. Audit applicability "
                "without answering the question. Return only JSON."
            ),
            image_paths=[asset.uri for asset in query.media_assets]
            + [asset.uri for asset in selected.experience.problem.media_assets],
            max_tokens=ea_gate_output_tokens(1),
            retry_max_tokens=self._runtime_config.token_budgets.gate_retry,
            required_keys={
                "same_question_intent",
                "same_visual_pattern",
                "same_option_semantics",
                "transfer_decision",
            },
            **self._runtime_config.sampling.for_role("ea_gate").to_kwargs(),
        )
        return self._response_payload(response)

    def admit_raw(
        self,
        query: InferenceInput,
        experiences: Sequence[ExperienceRecord],
        *,
        audit_feedback: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        retrieved = list(
            self.admit(query, experiences, audit_feedback=audit_feedback)
            if audit_feedback
            else self.admit(query, experiences)
        )[:3]
        def evaluate(row):
            retrieval_rank, selected = row
            case = self._raw_case(selected)
            audit_payload = self._audit_raw_candidate(
                query, selected, case, audit_feedback
            )
            statuses = (
                self._match(audit_payload.get("same_question_intent")),
                self._match(audit_payload.get("same_visual_pattern")),
                self._match(audit_payload.get("same_option_semantics")),
            )
            yes_count = sum(status is TransferMatch.YES for status in statuses)
            no_count = sum(status is TransferMatch.NO for status in statuses)
            partial_count = sum(
                status is TransferMatch.PARTIAL for status in statuses
            )
            transfer_decision = str(
                audit_payload.get("transfer_decision") or "fallback"
            ).lower()
            eligible = transfer_decision == "use" and no_count == 0
            audit_row = {
                "sample_id": selected.experience.problem.sample_id,
                "retrieval_rank": retrieval_rank,
                "retrieval_score": selected.score,
                "transfer_decision": transfer_decision,
                "same_question_intent": statuses[0].value,
                "same_visual_pattern": statuses[1].value,
                "same_option_semantics": statuses[2].value,
                "yes_count": yes_count,
                "no_count": no_count,
                "partial_count": partial_count,
                "eligible": eligible,
                "selected": False,
                "reason": str(audit_payload.get("reason") or ""),
            }
            if not eligible:
                return retrieval_rank, None, audit_row
            filtered = self.filter_visual_case(case, audit_payload)
            metadata = dict(selected.metadata)
            metadata.update({
                "prompt_payload": asdict(filtered),
                "raw_transfer_audit": dict(audit_payload),
                "raw_retrieval_rank": retrieval_rank,
            })
            admitted = AdmittedExperience(
                experience=selected.experience,
                criteria=selected.criteria,
                score=selected.score,
                metadata=metadata,
            )
            selection_key = (
                yes_count,
                -no_count,
                partial_count,
                selected.score,
                -retrieval_rank,
            )
            return retrieval_rank, (selection_key, admitted, audit_row), audit_row

        started = time.perf_counter()
        workers = min(
            len(retrieved) or 1,
            max(1, int(getattr(self._runtime_config.concurrency, "ea_workers", 4)) - 1),
        )
        with ThreadPoolExecutor(max_workers=workers) as executor:
            rows = list(executor.map(evaluate, enumerate(retrieved, 1)))
        rows.sort(key=lambda row: row[0])
        evaluated = [row[1] for row in rows if row[1] is not None]
        audit_rows = [row[2] for row in rows]
        audit_elapsed = time.perf_counter() - started

        admitted_rows = []
        selected_sample_id = None
        if evaluated:
            _, winner, winner_audit = max(evaluated, key=lambda row: row[0])
            winner_audit["selected"] = True
            admitted_rows = [winner]
            selected_sample_id = winner.experience.problem.sample_id
        return {
            "admitted": admitted_rows,
            "audits": {"candidates": audit_rows},
            "diagnostics": {
                "retrieved_count": len(retrieved),
                "audited_count": len(audit_rows),
                "eligible_count": len(evaluated),
                "selected_sample_id": selected_sample_id,
                "raw_mode": "TRANSFER" if admitted_rows else "CURRENT_ONLY",
                "selection_rule": (
                    "yes_desc,no_asc,partial_desc,retrieval_score_desc"
                ),
                "parallel_audit": {
                    "candidate_count": len(retrieved),
                    "max_workers": workers,
                    "barrier_reached": True,
                    "elapsed_seconds": audit_elapsed,
                },
                "audit_feedback_applied": bool(audit_feedback),
            },
        }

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
        output: List[Dict[str, Any]] = []
        seen = set()
        for row in rows:
            if not isinstance(row, dict):
                continue
            skill_id = str(row.get("skill_id") or "").strip()
            if not skill_id or skill_id in seen:
                continue
            seen.add(skill_id)
            output.append(row)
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
        ]
        selected: List[SkillAdmissionAudit] = []
        covered = set()
        while eligible and len(selected) < limit:
            def rank(row: SkillAdmissionAudit):
                priority = 2 if row.gate_decision is GateDecision.APPLICABLE else 1
                relevance = 2 if row.question_relevance == "yes" else 1
                evidence = 2 if row.required_evidence_present == "yes" else 1
                novelty = len(set(row.matched_visual_fields) - covered)
                return (
                    priority, relevance, evidence, novelty,
                    row.retrieval_score, row.schema_match_score,
                )

            winner = max(eligible, key=rank)
            eligible.remove(winner)
            winner.admission_mode = AdmissionMode.NORMAL
            selected.append(winner)
            covered.update(winner.matched_visual_fields)
        return selected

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

    def _audit_gap_score(
        self,
        audit_feedback: Optional[Mapping[str, Any]],
        *,
        dimensions: Iterable[str],
        content: Any,
    ) -> float:
        if not audit_feedback:
            return 0.0
        requested = {
            str(value)
            for value in audit_feedback.get("missing_evidence_dimensions", [])
            if str(value or "").strip()
        }
        available = {str(value) for value in dimensions if str(value or "").strip()}
        dimension_score = (
            len(requested & available) / len(requested) if requested else 0.0
        )
        clause_score = self.similarity(
            audit_feedback.get("failed_clauses", []), content
        )
        return 0.70 * dimension_score + 0.30 * clause_score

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

    def retrieve_skill_cards(
        self,
        bank_payload: Dict[str, Any],
        signature: Dict[str, Any],
        *,
        top_k: int,
        question: str = "",
        options: Any = None,
        audit_feedback: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        raw_skills = bank_payload.get("skills", []) if isinstance(bank_payload, dict) else []
        skills = self.deduplicate_skill_cards(raw_skills)
        current_intent = self.infer_question_intent(question, options)
        visible_fields = {
            str(key) for key, value in signature.items()
            if value not in (None, "", "unknown", [], {})
        }
        ranked = []
        for skill in skills:
            metadata = skill.get("metadata", {}) if isinstance(skill.get("metadata"), dict) else skill
            required_fields = {str(item) for item in metadata.get("required_visual_fields", [])}
            visual_score = (
                len(required_fields & visible_fields) / len(required_fields)
                if required_fields else 0.0
            )
            text_score = self.similarity(
                {"question": question, "options": options},
                {
                    "applicability_conditions": metadata.get("applicability_conditions", []),
                    "procedure": metadata.get("procedure", []),
                    "failure_boundaries": metadata.get("failure_boundaries", []),
                },
            )
            skill_intent = str(metadata.get("question_intent") or "")
            exact_intent = skill_intent == current_intent
            base_score = 0.70 * visual_score + 0.30 * text_score
            gap_score = self._audit_gap_score(
                audit_feedback,
                dimensions=metadata.get("visual_dimensions", []),
                content={
                    "applicability_conditions": metadata.get("applicability_conditions", []),
                    "procedure": metadata.get("procedure", []),
                    "failure_boundaries": metadata.get("failure_boundaries", []),
                },
            )
            retrieval_score = (
                0.75 * base_score + 0.25 * gap_score
                if audit_feedback
                else base_score
            )
            ranked.append((exact_intent, retrieval_score, visual_score, text_score, gap_score, skill))
        ranked.sort(key=lambda row: (-int(row[0]), -row[1], str(row[5].get("skill_id") or "")))
        same_intent = [row for row in ranked if row[0]]
        other_intents = [row for row in ranked if not row[0]]
        chosen = same_intent[:top_k]
        if len(chosen) < top_k:
            chosen.extend(other_intents[:top_k - len(chosen)])
        output: List[Dict[str, Any]] = []
        for rank, (exact_intent, score, visual_score, text_score, gap_score, skill) in enumerate(chosen, 1):
            metadata = skill.get("metadata", {}) if isinstance(skill.get("metadata"), dict) else skill
            output.append({
                "skill_id": skill.get("skill_id"),
                "schema_match_score": visual_score,
                "retrieval_score": score,
                "retrieval_rank": rank,
                "intent_match": exact_intent,
                "text_match_score": text_score,
                "audit_gap_score": gap_score,
                "question_intent": metadata.get("question_intent"),
                "visual_dimensions": list(metadata.get("visual_dimensions", [])),
                "required_visual_fields": list(metadata.get("required_visual_fields", [])),
                "applicability_conditions": list(metadata.get("applicability_conditions", [])),
                "procedure": list(metadata.get("procedure", [])),
                "failure_boundaries": list(metadata.get("failure_boundaries", [])),
                "support_sample_ids": list(metadata.get("support_sample_ids", [])),
            })
        return output

    @staticmethod
    def prepare_admitted_skill_cards(
        retrieved: List[Dict[str, Any]],
        admitted_audits: List[SkillAdmissionAudit],
        current_signature: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        del current_signature
        by_id = {str(card.get("skill_id") or ""): card for card in retrieved}
        output: List[Dict[str, Any]] = []
        for audit in admitted_audits:
            card = by_id.get(audit.skill_id)
            if card is None:
                continue
            admitted = deepcopy(card)
            admitted["admission_mode"] = AdmissionMode.NORMAL.value
            output.append(admitted)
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
                retrieval_score=float(card.get("retrieval_score") or 0.0),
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
            ))
        return audits

    def admit(
        self,
        query: InferenceInput,
        experiences: Sequence[ExperienceRecord],
        *,
        audit_feedback: Optional[Mapping[str, Any]] = None,
    ) -> Sequence[AdmittedExperience]:
        query_signature = query.metadata.get("visual_signature", {})
        ranked = []
        for index, experience in enumerate(experiences):
            experience_signature = experience.problem.metadata.get("visual_signature", {})
            visual = self.similarity(query_signature, experience_signature)
            intent = self.similarity(query.question, experience.problem.question)
            option_match = self.similarity(query.options, experience.problem.options)
            base_score = 0.65 * visual + 0.25 * intent + 0.10 * option_match
            gap_score = self._audit_gap_score(
                audit_feedback,
                dimensions=experience_signature.keys(),
                content={
                    "question": experience.problem.question,
                    "options": [option.content for option in experience.problem.options],
                },
            )
            score = 0.75 * base_score + 0.25 * gap_score if audit_feedback else base_score
            criteria = (
                TransferCriterion("visual_similarity", visual),
                TransferCriterion("intent_similarity", intent),
                TransferCriterion("option_similarity", option_match),
            )
            if audit_feedback:
                criteria += (TransferCriterion("audit_gap_similarity", gap_score),)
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
