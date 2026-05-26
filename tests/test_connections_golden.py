"""Round-trip tests for the connections golden repository (slice 14)."""

from __future__ import annotations

from pathlib import Path

from benchrag.connections.golden import (
    GoldenConnection,
    GoldenConnectionRepository,
    GoldenLink,
)


def test_save_and_load_round_trip(tmp_path: Path):
    repo = GoldenConnectionRepository(root=tmp_path)
    entries = [
        GoldenConnection(
            id="conn-001",
            idea_a="attention",
            idea_b="memory",
            expected_links=[
                GoldenLink(
                    claim_summary="Flash Attention reduces peak memory.",
                    expected_chunk_ids=["c_42", "c_43"],
                )
            ],
            notes="hand-curated from chapter 7",
        )
    ]
    repo.save("ds1", entries)
    out = tmp_path / "ds1" / "golden" / "connections.json"
    assert out.exists()
    assert repo.load("ds1") == entries


def test_load_missing_returns_empty(tmp_path: Path):
    repo = GoldenConnectionRepository(root=tmp_path)
    assert repo.load("ds-never-touched") == []
