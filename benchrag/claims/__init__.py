"""Claims dimension (slice 14).

A *claim* is a statement an operator asks the corpus to adjudicate.
The :class:`ClaimService` drives an LLM to emit a structured
:class:`ClaimVerdict` (stance + evidence + rationale); the metric in
:mod:`benchrag.claims.metrics` scores it against a hand-curated golden
file.
"""

from benchrag.claims.models import (
    ClaimEvidence,
    ClaimVerdict,
    EvidenceLabel,
    Stance,
)

__all__ = ["ClaimEvidence", "ClaimVerdict", "EvidenceLabel", "Stance"]
