"""Tests for the synthetic claims generator (slice 23)."""

from __future__ import annotations

import random

from benchrag.claims.generate import generate_synthetic_claims
from benchrag.claims.golden import GoldenClaim
from benchrag.generation.base import GeneratedResponse
from benchrag.models.chunk import Chunk


class _ScriptedGenerator:
    generator_id = "ollama:fake-qwen"

    def __init__(self):
        self.calls: list[str] = []
        self._next = 0

    def chat(self, messages, **_):
        user = next(m for m in messages if m["role"] == "user")
        self.calls.append(user["content"])
        self._next += 1
        return GeneratedResponse(
            answer=f"Claim derived from chunk #{self._next}.",
            model="fake",
            generator_id=self.generator_id,
        )


def _chunks(n: int) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"c_{i}",
            text=f"chunk body {i} asserts something_{i}",
            heading_path=["S"],
            page=i,
        )
        for i in range(n)
    ]


def test_generate_synthetic_claims_one_per_sampled_chunk():
    chunks = _chunks(5)
    gen = _ScriptedGenerator()

    entries = generate_synthetic_claims(
        chunks=chunks, generator=gen, n=3, rng=random.Random(42)
    )

    assert len(entries) == 3
    assert all(isinstance(e, GoldenClaim) for e in entries)
    assert len(gen.calls) == 3
    for entry in entries:
        # Synthetic claims are always supported by their source chunk —
        # refute / no_evidence cases are inherently harder for an LLM
        # to fabricate well and stay hand-authored.
        assert entry.expected_stance == "supported"
        assert len(entry.expected_evidence) == 1
        assert entry.expected_evidence[0].label == "support"
        assert entry.expected_evidence[0].chunk_id.startswith("c_")


def test_generate_synthetic_claims_caps_at_corpus_size():
    chunks = _chunks(2)
    entries = generate_synthetic_claims(
        chunks=chunks, generator=_ScriptedGenerator(), n=10, rng=random.Random(0)
    )
    assert len(entries) == 2


def test_generate_synthetic_claims_empty_chunks_returns_empty():
    entries = generate_synthetic_claims(
        chunks=[], generator=_ScriptedGenerator(), n=5, rng=random.Random(0)
    )
    assert entries == []


def test_generate_synthetic_claims_seeded_is_deterministic():
    chunks = _chunks(8)
    seed = 11
    a = generate_synthetic_claims(
        chunks=chunks, generator=_ScriptedGenerator(), n=3, rng=random.Random(seed)
    )
    b = generate_synthetic_claims(
        chunks=chunks, generator=_ScriptedGenerator(), n=3, rng=random.Random(seed)
    )
    assert [e.expected_evidence[0].chunk_id for e in a] == [
        e.expected_evidence[0].chunk_id for e in b
    ]
