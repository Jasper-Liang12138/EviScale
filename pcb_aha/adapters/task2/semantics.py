from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set

from pcb_aha.contracts import (
    AnswerBundle,
    BundleStatus,
    CandidateExpression,
    ClauseLogic,
    ClauseParseDiagnostic,
    ClauseStatus,
    InferenceInput,
    OptionClause,
    QueryPolarity,
    QuestionSemantics,
)


LEGAL_ANSWERS = frozenset("ABCDE")
NON_E_ANSWERS = frozenset("ABCD")
FUNCTIONAL_TERMS = {
    "application", "applications", "used", "driver", "drivers", "filter",
    "filters", "converter", "converters", "rectifier", "rectifiers",
    "management", "sensor", "logic", "oscillator", "mosfet", "mosfets",
    "capacitor", "capacitors",
}
DIRECTION_FRAGMENTS = {"left", "right", "upper", "lower", "top", "bottom"}


def _tokens(text: str) -> Set[str]:
    aliases = {
        "pins": "pin", "visible": "", "component": "", "the": "",
        "is": "", "are": "",
    }
    return {
        aliases.get(token, token)
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if aliases.get(token, token)
    }


def _clause_logic(parts: List[str], full_text: str) -> ClauseLogic:
    if len(parts) > 1 and _tokens(full_text) & FUNCTIONAL_TERMS:
        return ClauseLogic.OR_ALTERNATIVE
    return ClauseLogic.AND_REQUIRED


def _proposition_status(
    option_clauses: List[OptionClause],
    alignments: Mapping[str, Mapping[str, Dict[str, Any]]],
    answer: str,
) -> ClauseStatus:
    statuses = {
        clause.clause_id: ClauseStatus(
            str(
                alignments.get(answer, {})
                .get(clause.clause_id, {})
                .get("status")
                or ClauseStatus.NEI.value
            )
        )
        for clause in option_clauses
    }
    required = [row for row in option_clauses if row.logic is ClauseLogic.AND_REQUIRED]
    alternatives = [
        row for row in option_clauses if row.logic is ClauseLogic.OR_ALTERNATIVE
    ]
    if any(statuses[row.clause_id] is ClauseStatus.REFUTES for row in required):
        return ClauseStatus.REFUTES
    if alternatives and all(
        statuses[row.clause_id] is ClauseStatus.REFUTES for row in alternatives
    ):
        return ClauseStatus.REFUTES
    required_supported = all(
        statuses[row.clause_id] is ClauseStatus.SUPPORTS for row in required
    )
    alternatives_supported = not alternatives or any(
        statuses[row.clause_id] is ClauseStatus.SUPPORTS for row in alternatives
    )
    if option_clauses and required_supported and alternatives_supported:
        return ClauseStatus.SUPPORTS
    return ClauseStatus.NEI


class Task2SemanticsPolicy:
    legal_answer_ids = LEGAL_ANSWERS
    non_e_answer_ids = NON_E_ANSWERS

    @staticmethod
    def normalize_answer(value: Any) -> Optional[str]:
        answer = str(value or "").strip().upper()
        return answer if answer in LEGAL_ANSWERS else None

    @staticmethod
    def question_semantics(
        polarity: QueryPolarity, rule: str
    ) -> QuestionSemantics:
        return QuestionSemantics(polarity, rule)

    def analyze(self, query: InferenceInput) -> Mapping[str, Any]:
        return {
            "legal_answer_ids": sorted(self.legal_answer_ids),
            "options": {
                option.option_id: option.content for option in query.options
            },
        }

    def compile_expressions(
        self,
        query: InferenceInput,
        candidates: Iterable[CandidateExpression],
    ) -> Dict[str, CandidateExpression]:
        legal = {option.option_id for option in query.options}
        return {
            candidate.answer.answer_id: candidate
            for candidate in candidates
            if candidate.answer is not None
            and candidate.answer.answer_id in legal
        }

    def compile_clauses(
        self,
        query: InferenceInput,
        candidate_ids: Set[str],
    ) -> Dict[str, List[OptionClause]]:
        option_text = {
            option.option_id: option.content for option in query.options
        }
        clause_answers = set(candidate_ids & NON_E_ANSWERS)
        if "E" in candidate_ids:
            clause_answers.update(NON_E_ANSWERS)
        return self.parse_program_option_clauses(
            option_text,
            proposed_answers=clause_answers,
        )

    def evaluate_special_candidates(
        self,
        query: InferenceInput,
        candidate_ids: Set[str],
        clauses: Mapping[str, List[OptionClause]],
        alignments: Mapping[str, Mapping[str, Dict[str, Any]]],
        semantics: QuestionSemantics,
    ) -> Dict[str, AnswerBundle]:
        if "E" not in candidate_ids:
            return {}
        return {
            "E": self.evaluate_e_gate(
                candidate_ids,
                clauses,
                alignments,
                query_mode=semantics.polarity,
            )
        }

    def parse_program_option_clauses(
        self,
        options: Mapping[str, str],
        *,
        proposed_answers: Set[str],
        diagnostics: Optional[List[ClauseParseDiagnostic]] = None,
    ) -> Dict[str, List[OptionClause]]:
        result: Dict[str, List[OptionClause]] = {}
        for answer in sorted(proposed_answers & NON_E_ANSWERS):
            text = str(options.get(answer) or "").strip()
            if not text:
                result[answer] = []
                continue
            comma_parts = [
                part.strip(" .")
                for part in re.split(r"\s*[,;]\s*", text)
                if part.strip(" .")
            ]
            if (
                len(comma_parts) > 1
                and _clause_logic(comma_parts, text) is ClauseLogic.OR_ALTERNATIVE
            ):
                parts, logic = comma_parts, ClauseLogic.OR_ALTERNATIVE
            else:
                parts = [
                    part.strip(" .")
                    for part in re.split(r"\s+and\s+", text, flags=re.I)
                    if part.strip(" .")
                ]
                logic = ClauseLogic.AND_REQUIRED
            fallback_reason = ""
            rejected_parts: List[str] = []
            if len(parts) > 1:
                for part in parts:
                    tokens = _tokens(part)
                    normalized = part.strip().lower()
                    if len(tokens) < 2 or normalized in DIRECTION_FRAGMENTS:
                        fallback_reason = "fragmented_clause"
                        rejected_parts.append(part)
                if any(
                    re.match(r"^(?:and|or|,|;)|(?:and|or|,|;)$", part.strip(), re.I)
                    for part in parts
                ):
                    fallback_reason = fallback_reason or "dangling_coordination"
                    rejected_parts.extend(
                        part for part in parts if part not in rejected_parts
                    )
            if fallback_reason:
                parts, logic = [text], ClauseLogic.AND_REQUIRED
            if diagnostics is not None:
                diagnostics.append(
                    ClauseParseDiagnostic(
                        answer=answer,
                        fallback_used=bool(fallback_reason),
                        fallback_reason=fallback_reason,
                        rejected_parts=rejected_parts,
                    )
                )
            result[answer] = [
                OptionClause(f"{answer}_CL{index}", answer, part, logic)
                for index, part in enumerate(parts, 1)
            ]
        return result

    def evaluate_e_gate(
        self,
        proposed_answers: Set[str],
        clauses: Mapping[str, List[OptionClause]],
        alignments: Mapping[str, Mapping[str, Dict[str, Any]]],
        *,
        query_mode: QueryPolarity,
    ) -> AnswerBundle:
        target = (
            ClauseStatus.REFUTES
            if query_mode is QueryPolarity.SELECT_TRUE
            else ClauseStatus.SUPPORTS
        )
        e_valid = "E" in proposed_answers and all(
            _proposition_status(clauses.get(answer, []), alignments, answer)
            is target
            for answer in NON_E_ANSWERS
        )
        return AnswerBundle(
            "E",
            BundleStatus.FULL if e_valid else BundleStatus.INVALID,
            special_rule_valid=e_valid,
            metadata={"task2_e_gate_valid": e_valid},
        )
