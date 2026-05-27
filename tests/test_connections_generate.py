"""Tests for the synthetic connections generator (slice 23)."""

from __future__ import annotations

import random

from benchrag.connections.generate import generate_synthetic_connections
from benchrag.connections.golden import GoldenConnection
from benchrag.generation.base import GeneratedResponse
from benchrag.models.chunk import Chunk


class _ScriptedGenerator:
    """Returns canned tagged output that the parser can split on."""

    generator_id = "ollama:fake-qwen"

    def __init__(self):
        self.calls: list[str] = []
        self._next = 0

    def chat(self, messages, **_):
        user = next(m for m in messages if m["role"] == "user")
        self.calls.append(user["content"])
        self._next += 1
        answer = (
            f"IDEA_A: idea about chunk pair #{self._next} A\n"
            f"IDEA_B: idea about chunk pair #{self._next} B\n"
            f"CONNECTION: pair #{self._next} relates A to B"
        )
        return GeneratedResponse(
            answer=answer,
            model="fake",
            generator_id=self.generator_id,
        )


def _chunks(n: int) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"c_{i}",
            text=f"chunk body {i} talks about topic_{i}",
            heading_path=["S"],
            page=i,
        )
        for i in range(n)
    ]


def test_generate_synthetic_connections_one_per_sampled_pair():
    chunks = _chunks(6)
    gen = _ScriptedGenerator()

    entries = generate_synthetic_connections(
        chunks=chunks, generator=gen, n=3, rng=random.Random(42)
    )

    assert len(entries) == 3
    assert all(isinstance(e, GoldenConnection) for e in entries)
    # One generator call per pair.
    assert len(gen.calls) == 3
    # Each connection points at exactly two distinct chunks via its
    # single expected_link.
    for entry in entries:
        assert len(entry.expected_links) == 1
        link = entry.expected_links[0]
        assert len(link.expected_chunk_ids) == 2
        assert link.expected_chunk_ids[0] != link.expected_chunk_ids[1]


def test_generate_synthetic_connections_caps_at_corpus_size():
    # 5 chunks → 2 pairs max (one chunk left unpaired).
    chunks = _chunks(5)
    entries = generate_synthetic_connections(
        chunks=chunks, generator=_ScriptedGenerator(), n=10, rng=random.Random(0)
    )
    assert len(entries) == 2


def test_generate_synthetic_connections_empty_chunks_returns_empty():
    entries = generate_synthetic_connections(
        chunks=[], generator=_ScriptedGenerator(), n=5, rng=random.Random(0)
    )
    assert entries == []


def test_generate_synthetic_connections_single_chunk_returns_empty():
    # Can't form a pair from one chunk.
    entries = generate_synthetic_connections(
        chunks=_chunks(1), generator=_ScriptedGenerator(), n=5, rng=random.Random(0)
    )
    assert entries == []


def test_generate_synthetic_connections_seeded_is_deterministic():
    chunks = _chunks(8)
    seed = 7
    a = generate_synthetic_connections(
        chunks=chunks, generator=_ScriptedGenerator(), n=3, rng=random.Random(seed)
    )
    b = generate_synthetic_connections(
        chunks=chunks, generator=_ScriptedGenerator(), n=3, rng=random.Random(seed)
    )
    assert [e.expected_links[0].expected_chunk_ids for e in a] == [
        e.expected_links[0].expected_chunk_ids for e in b
    ]


def test_generate_synthetic_connections_parses_tagged_output():
    # Verify the generator's tagged response is parsed into idea_a /
    # idea_b / claim_summary correctly.
    chunks = _chunks(2)
    entries = generate_synthetic_connections(
        chunks=chunks, generator=_ScriptedGenerator(), n=1, rng=random.Random(0)
    )
    assert len(entries) == 1
    e = entries[0]
    assert e.idea_a == "idea about chunk pair #1 A"
    assert e.idea_b == "idea about chunk pair #1 B"
    assert e.expected_links[0].claim_summary == "pair #1 relates A to B"
