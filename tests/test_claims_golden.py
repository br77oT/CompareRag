"""Round-trip tests for the claims golden repository (slice 14)."""

from __future__ import annotations

from pathlib import Path

from benchrag.claims.golden import (
    GoldenClaim,
    GoldenClaimRepository,
    GoldenEvidence,
)
from benchrag.claims.models import EvidenceLabel, Stance


def test_save_and_load_round_trip(tmp_path: Path):
    repo = GoldenClaimRepository(root=tmp_path)
    entries = [
        GoldenClaim(
            id="claim-001",
            claim="Transformers always outperform LSTMs on long-context tasks.",
            expected_stance=Stance.REFUTED,
            expected_evidence=[
                GoldenEvidence(chunk_id="c_55", label=EvidenceLabel.REFUTE),
                GoldenEvidence(chunk_id="c_66", label=EvidenceLabel.NEUTRAL),
            ],
            notes="counter-example in chapter 12",
        )
    ]
    repo.save("ds1", entries)
    out = tmp_path / "ds1" / "golden" / "claims.json"
    assert out.exists()
    assert repo.load("ds1") == entries


def test_load_missing_returns_empty(tmp_path: Path):
    repo = GoldenClaimRepository(root=tmp_path)
    assert repo.load("ds-never-touched") == []
