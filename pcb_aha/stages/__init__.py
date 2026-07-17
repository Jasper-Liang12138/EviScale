"""Task-neutral implementations of the three AHA stages."""

from .evidence_adjudication import (
    align_evidence_to_candidates,
    build_answer_bundles,
    normalize_atomic_observations,
    run_contrastive_tie,
    run_forced_choice,
    select_by_evidence,
    verify_atomic_observations,
)
from .experience_admission import run_experience_admission
from .hypothesis_generation import (
    generate_source_hypothesis,
    run_source_separated_generation,
)

__all__ = [
    "align_evidence_to_candidates",
    "build_answer_bundles",
    "generate_source_hypothesis",
    "normalize_atomic_observations",
    "run_contrastive_tie",
    "run_experience_admission",
    "run_forced_choice",
    "run_source_separated_generation",
    "select_by_evidence",
    "verify_atomic_observations",
]
