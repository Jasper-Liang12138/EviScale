"""Task-neutral implementations of the three EviScale stages."""

from .evidence_adjudication import (
    build_answer_bundles,
    clause_verdict_schema,
    parse_clause_verdicts,
    run_contrastive_tie,
    run_forced_choice,
    select_by_evidence,
)
from .experience_admission import run_experience_admission
from .hypothesis_generation import (
    generate_source_hypothesis,
    run_source_separated_generation,
)

__all__ = [
    "build_answer_bundles",
    "clause_verdict_schema",
    "parse_clause_verdicts",
    "generate_source_hypothesis",
    "run_contrastive_tie",
    "run_experience_admission",
    "run_forced_choice",
    "run_source_separated_generation",
    "select_by_evidence",
]
