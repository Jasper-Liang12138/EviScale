from __future__ import annotations

import os
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from eviscale.contracts import (
    AnswerBundle,
    BundleStatus,
    CandidateExpression,
    ClauseLogic,
    ClauseParseDiagnostic,
    ClauseTruth,
    InferenceInput,
    OptionClause,
    QueryPolarity,
    QuestionSemantics,
    SemanticSpec,
)


LEGAL_ANSWERS = frozenset("ABCDE")
NON_E_ANSWERS = frozenset("ABCD")
NEGATIVE_LEMMAS = {"incorrect", "false", "wrong", "except"}
OPTION_POLARITY_LEMMAS = {"correct", "incorrect", "false", "wrong"}
PROTECTED_COORDINATION_LABELS = {"NP", "NML", "QP", "PP", "ADJP"}
NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven",
    "eight", "nine", "ten", "eleven", "twelve",
}


def _configure_cpu_runtime() -> None:
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    thread_count = os.environ.get("EVISCALE_STANZA_CPU_THREADS", os.environ.get("AHA_STANZA_CPU_THREADS", "4"))
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(key, thread_count)


class StanzaSemanticParser:
    """English constituency parser with deterministic, offline-only startup."""

    def __init__(self, *, pipeline: Any = None) -> None:
        self._pipeline = pipeline

    def initialize(self) -> None:
        if self._pipeline is not None:
            return
        _configure_cpu_runtime()
        try:
            import stanza
            import torch
            from stanza.pipeline.core import DownloadMethod
        except ImportError as exc:
            raise RuntimeError(
                "Stanza is required; install stanza before starting EviScale"
            ) from exc
        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        try:
            self._pipeline = stanza.Pipeline(
                lang="en",
                processors="tokenize,pos,lemma,constituency",
                package="default",
                use_gpu=False,
                download_method=DownloadMethod.NONE,
            )
        except Exception as exc:
            raise RuntimeError(
                "Stanza English constituency model is unavailable; download it "
                "before starting EviScale"
            ) from exc

    def document(self, text: str) -> Any:
        self.initialize()
        document = self._pipeline(text)
        if not getattr(document, "sentences", None):
            raise ValueError("Stanza returned no sentence")
        return document

    def lemmas(self, text: str) -> List[str]:
        document = self.document(text)
        return [
            str(getattr(word, "lemma", None) or getattr(word, "text", "")).lower()
            for sentence in document.sentences
            for word in sentence.words
        ]

    def parse_option(
        self, answer: str, original_text: str
    ) -> Tuple[List[OptionClause], ClauseParseDiagnostic]:
        if not original_text.strip():
            return [], ClauseParseDiagnostic(answer, True, "empty_option", [])
        try:
            document = self.document(original_text)
            tokens, ancestors = _token_structure(document)
            spans, logic = _safe_spans(original_text, tokens, ancestors)
        except Exception as exc:
            spans = [(0, len(original_text))]
            logic = ClauseLogic.ATOMIC
            reason = f"stanza_parse_error:{type(exc).__name__}"
        else:
            compound = bool(re.search(r"[,;]|\b(?:and|or)\b", original_text, re.I))
            reason = "atomic_fallback" if compound and len(spans) == 1 else ""
        clauses = [
            OptionClause(
                clause_id=f"{answer}_CL{index}",
                answer=answer,
                text=original_text[start:end],
                logic=logic,
                source_start=start,
                source_end=end,
            )
            for index, (start, end) in enumerate(spans, 1)
        ]
        return clauses, ClauseParseDiagnostic(
            answer=answer,
            fallback_used=bool(reason),
            fallback_reason=reason,
            rejected_parts=[],
        )


def _token_structure(
    document: Any,
) -> Tuple[List[Tuple[str, int, int, str]], List[Tuple[str, ...]]]:
    if len(document.sentences) != 1:
        raise ValueError("multi-sentence option is not safe to split")
    sentence = document.sentences[0]
    tokens: List[Tuple[str, int, int, str]] = []
    for token in sentence.tokens:
        start = getattr(token, "start_char", None)
        end = getattr(token, "end_char", None)
        if start is None or end is None:
            words = list(getattr(token, "words", ()) or ())
            start = getattr(words[0], "start_char", None) if words else None
            end = getattr(words[-1], "end_char", None) if words else None
        if start is None or end is None:
            raise ValueError("Stanza token offsets are unavailable")
        words = list(getattr(token, "words", ()) or ())
        xpos = str(getattr(words[0], "xpos", "") or "") if words else ""
        tokens.append(
            (str(getattr(token, "text", "")), int(start), int(end), xpos)
        )

    ancestors: List[Tuple[str, ...]] = [tuple() for _ in tokens]
    leaf_index = 0

    def walk(node: Any, labels: Tuple[str, ...]) -> None:
        nonlocal leaf_index
        children = list(getattr(node, "children", ()) or ())
        label = str(getattr(node, "label", "") or "")
        next_labels = labels
        if label:
            next_labels = labels + (label,)
        if not children:
            if leaf_index < len(ancestors):
                ancestors[leaf_index] = next_labels
            leaf_index += 1
            return
        for child in children:
            walk(child, next_labels)

    walk(sentence.constituency, tuple())
    if leaf_index != len(tokens):
        raise ValueError("constituency leaves do not match token offsets")
    return tokens, ancestors


def _safe_spans(
    text: str,
    tokens: Sequence[Tuple[str, int, int, str]],
    ancestors: Sequence[Tuple[str, ...]],
) -> Tuple[List[Tuple[int, int]], ClauseLogic]:
    separators: List[Tuple[int, str]] = []
    for index, (token, _, _, _) in enumerate(tokens):
        lower = token.lower()
        if lower not in {"and", "or"} and token not in {",", ";"}:
            continue
        protected = set(ancestors[index]) & PROTECTED_COORDINATION_LABELS
        if protected:
            top_level_np_attribute_comma = (
                token == ","
                and protected == {"NP"}
                and ancestors[index].count("NP") == 1
                and _comma_has_numeric_attribute(tokens, index)
            )
            top_level_semicolon = (
                token == ";"
                and protected == {"NP"}
                and ancestors[index].count("NP") == 1
            )
            if not top_level_np_attribute_comma and not top_level_semicolon:
                continue
        separators.append((index, lower if lower in {"and", "or"} else token))

    logical = {value for _, value in separators if value in {"and", "or"}}
    if not separators or logical == {"and", "or"}:
        return [(0, len(text))], ClauseLogic.ATOMIC

    ranges: List[Tuple[int, int]] = []
    cursor = 0
    for separator_index, _ in separators:
        if separator_index > cursor:
            ranges.append((cursor, separator_index))
        cursor = separator_index + 1
    if cursor < len(tokens):
        ranges.append((cursor, len(tokens)))
    if len(ranges) < 2:
        return [(0, len(text))], ClauseLogic.ATOMIC
    if any(value == "," for _, value in separators) and any(
        _is_bare_numeric_range(tokens[left:right])
        for left, right in ranges[1:]
    ):
        return [(0, len(text))], ClauseLogic.ATOMIC

    spans: List[Tuple[int, int]] = []
    for left, right in ranges:
        segment = [row for row in tokens[left:right] if row[0] not in {",", ";"}]
        if not segment:
            return [(0, len(text))], ClauseLogic.ATOMIC
        start, end = segment[0][1], segment[-1][2]
        if start >= end or not text[start:end].strip():
            return [(0, len(text))], ClauseLogic.ATOMIC
        spans.append((start, end))
    logic = ClauseLogic.OR_ALTERNATIVE if logical == {"or"} else ClauseLogic.AND_REQUIRED
    return spans, logic


def _comma_has_numeric_attribute(
    tokens: Sequence[Tuple[str, int, int, str]], comma_index: int
) -> bool:
    left = tokens[:comma_index]
    right = tokens[comma_index + 1:]
    return bool(left and right and any(
        token.lower() in NUMBER_WORDS
        or token.isdigit()
        or xpos == "CD"
        for token, _, _, xpos in left + right
    ))


def _is_bare_numeric_range(
    tokens: Sequence[Tuple[str, int, int, str]],
) -> bool:
    meaningful = [row for row in tokens if row[0] not in {",", ";"}]
    if len(meaningful) != 1:
        return False
    token, _, _, xpos = meaningful[0]
    return token.isdigit() or xpos == "CD"


def _question_polarity(
    parser: StanzaSemanticParser,
    question: str,
    options: Mapping[str, str],
) -> QuestionSemantics:
    question_lemmas = parser.lemmas(question)
    negative = bool(NEGATIVE_LEMMAS & set(question_lemmas)) or any(
        left == "not" and right in {"correct", "true"}
        for left, right in zip(question_lemmas, question_lemmas[1:])
    )
    if not negative:
        return QuestionSemantics(QueryPolarity.SELECT_TRUE, "default_select_true")
    encoded = 0
    for answer, text in options.items():
        if str(answer).upper() == "E":
            continue
        encoded += bool(OPTION_POLARITY_LEMMAS & set(parser.lemmas(text)))
    if encoded >= 2:
        return QuestionSemantics(
            QueryPolarity.SELECT_TRUE,
            "options_encode_proposition_polarity",
        )
    return QuestionSemantics(
        QueryPolarity.SELECT_FALSE,
        "question_negative_selector",
    )


def _expression_truth(
    option_clauses: Sequence[OptionClause],
    verdicts: Mapping[str, Any],
) -> ClauseTruth:
    if not option_clauses:
        return ClauseTruth.NEI
    statuses = [
        (
            verdicts[clause.clause_id].truth
            if hasattr(verdicts.get(clause.clause_id), "truth")
            else ClauseTruth(str(
                (verdicts.get(clause.clause_id) or {}).get("truth")
                or ClauseTruth.NEI.value
            ))
        )
        for clause in option_clauses
    ]
    logic = option_clauses[0].logic
    if logic is ClauseLogic.OR_ALTERNATIVE:
        if ClauseTruth.ENTAILED in statuses:
            return ClauseTruth.ENTAILED
        if all(status is ClauseTruth.CONTRADICTED for status in statuses):
            return ClauseTruth.CONTRADICTED
        return ClauseTruth.NEI
    if ClauseTruth.CONTRADICTED in statuses:
        return ClauseTruth.CONTRADICTED
    if all(status is ClauseTruth.ENTAILED for status in statuses):
        return ClauseTruth.ENTAILED
    return ClauseTruth.NEI


class Task2SemanticsPolicy:
    legal_answer_ids = LEGAL_ANSWERS
    non_e_answer_ids = NON_E_ANSWERS

    def __init__(self, parser: Optional[StanzaSemanticParser] = None) -> None:
        self.parser = parser or StanzaSemanticParser()

    def initialize(self) -> None:
        self.parser.initialize()

    @staticmethod
    def normalize_answer(value: Any) -> Optional[str]:
        answer = str(value or "").strip().upper()
        return answer if answer in LEGAL_ANSWERS else None

    def analyze(self, query: InferenceInput) -> Mapping[str, Any]:
        options = {option.option_id: option.content for option in query.options}
        semantics = _question_polarity(self.parser, query.question, options)
        return {
            "query_polarity": semantics.polarity.value,
            "polarity_rule": semantics.polarity_rule,
        }

    def compile_semantics(
        self,
        query: InferenceInput,
        candidate_ids: Set[str],
    ) -> SemanticSpec:
        option_text = {option.option_id: option.content for option in query.options}
        semantics = _question_polarity(self.parser, query.question, option_text)
        clause_answers = set(candidate_ids & NON_E_ANSWERS)
        if "E" in candidate_ids:
            clause_answers.update(NON_E_ANSWERS)
        clauses: Dict[str, List[OptionClause]] = {}
        diagnostics: List[ClauseParseDiagnostic] = []
        for answer in sorted(clause_answers):
            rows, diagnostic = self.parser.parse_option(
                answer, str(option_text.get(answer) or "")
            )
            clauses[answer] = rows
            diagnostics.append(diagnostic)
        return SemanticSpec(semantics, clauses, diagnostics)

    def compile_expressions(
        self,
        query: InferenceInput,
        candidates: Iterable[CandidateExpression],
    ) -> Dict[str, CandidateExpression]:
        legal = {option.option_id for option in query.options}
        return {
            candidate.answer.answer_id: candidate
            for candidate in candidates
            if candidate.answer is not None and candidate.answer.answer_id in legal
        }

    def evaluate_special_candidates(
        self,
        query: InferenceInput,
        candidate_ids: Set[str],
        clauses: Mapping[str, List[OptionClause]],
        verdicts: Mapping[str, Any],
        semantics: QuestionSemantics,
    ) -> Dict[str, AnswerBundle]:
        if "E" not in candidate_ids:
            return {}
        target = (
            ClauseTruth.CONTRADICTED
            if semantics.polarity is QueryPolarity.SELECT_TRUE
            else ClauseTruth.ENTAILED
        )
        opposite = (
            ClauseTruth.ENTAILED
            if target is ClauseTruth.CONTRADICTED
            else ClauseTruth.CONTRADICTED
        )
        statuses = {
            answer: _expression_truth(clauses.get(answer, ()), verdicts)
            for answer in NON_E_ANSWERS
        }
        e_valid = all(status is target for status in statuses.values())
        grounded_invalid_answers = [
            answer for answer, status in statuses.items() if status is opposite
        ]
        return {
            "E": AnswerBundle(
                answer="E",
                status=BundleStatus.FULL if e_valid else BundleStatus.INVALID,
                expression_truth=target if e_valid else ClauseTruth.NEI,
                special_rule_valid=e_valid,
                metadata={
                    "task2_e_rule_valid": e_valid,
                    "grounded_invalid": bool(grounded_invalid_answers),
                    "grounded_invalid_answers": grounded_invalid_answers,
                },
            )
        }
