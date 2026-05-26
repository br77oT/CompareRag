"""Structured-output schema for the claims dimension (slice 14)."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class EvidenceLabel(str, Enum):
    SUPPORT = "support"
    REFUTE = "refute"
    NEUTRAL = "neutral"


class Stance(str, Enum):
    SUPPORTED = "supported"
    REFUTED = "refuted"
    MIXED = "mixed"
    NO_EVIDENCE = "no_evidence"


class ClaimEvidence(BaseModel):
    """One quoted span from a retrieved chunk that bears on the claim."""

    chunk_id: str
    quote: str = ""
    label: EvidenceLabel


class ClaimVerdict(BaseModel):
    """LLM-emitted verdict on a single claim."""

    claim: str
    stance: Stance
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[ClaimEvidence] = Field(default_factory=list)
    rationale: str = ""
