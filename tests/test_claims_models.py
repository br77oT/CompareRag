"""Tests for the claim-verdict Pydantic schema (slice 14).

The model is the structured-output contract for :class:`ClaimService`
and feeds the Chat UI's verdict panel + the leaderboard's ``claim``
dimension.
"""

from __future__ import annotations

import pytest

from benchrag.claims.models import (
    ClaimEvidence,
    ClaimVerdict,
    EvidenceLabel,
    Stance,
)


def test_claim_verdict_round_trip_through_json():
    verdict = ClaimVerdict(
        claim="X always outperforms Y",
        stance=Stance.REFUTED,
        confidence=0.72,
        rationale="Counter-evidence in chapter 12.",
        evidence=[
            ClaimEvidence(chunk_id="c_55", quote="X fails on …", label=EvidenceLabel.REFUTE),
            ClaimEvidence(chunk_id="c_66", quote="mixed result", label=EvidenceLabel.NEUTRAL),
        ],
    )
    parsed = ClaimVerdict.model_validate_json(verdict.model_dump_json())
    assert parsed == verdict


def test_evidence_label_validates_enum_values():
    with pytest.raises(ValueError):
        ClaimEvidence(chunk_id="c_1", quote="x", label="endorse")  # type: ignore[arg-type]


def test_stance_validates_enum_values():
    with pytest.raises(ValueError):
        ClaimVerdict(
            claim="x",
            stance="undecided",  # type: ignore[arg-type]
            confidence=0.5,
            rationale="r",
            evidence=[],
        )


def test_confidence_must_be_in_unit_interval():
    with pytest.raises(ValueError):
        ClaimVerdict(
            claim="x",
            stance=Stance.NO_EVIDENCE,
            confidence=1.1,
            rationale="r",
            evidence=[],
        )
