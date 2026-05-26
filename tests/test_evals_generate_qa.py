"""Tests for the synthetic QA generator (slice 09)."""

from __future__ import annotations

import random

from benchrag.evals.generate_qa import generate_synthetic_qa
from benchrag.evals.golden import GoldenQA
from benchrag.generation.base import GeneratedResponse
from benchrag.models.chunk import Chunk


class _ScriptedGenerator:
    """Returns a different question for each chunk text, in call order."""

    generator_id = "ollama:fake-qwen"

    def __init__(self):
        self.calls: list[str] = []
        self._next = 0

    def chat(self, messages, **_):
        # The user prompt is always the second message; record the chunk
        # text the generator was asked about (verifies the prompt is
        # actually wired to the chunk content).
        user = next(m for m in messages if m["role"] == "user")
        self.calls.append(user["content"])
        self._next += 1
        return GeneratedResponse(
            answer=f"What is the topic of chunk #{self._next}?",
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


def test_generate_synthetic_qa_one_per_sampled_chunk():
    chunks = _chunks(5)
    gen = _ScriptedGenerator()

    entries = generate_synthetic_qa(
        chunks=chunks, generator=gen, n=3, rng=random.Random(42)
    )

    assert len(entries) == 3
    assert all(isinstance(e, GoldenQA) for e in entries)
    # answer_chunk_ids is exactly the sampled chunk's id (one-Q-per-chunk).
    for entry in entries:
        assert len(entry.answer_chunk_ids) == 1
        assert entry.answer_chunk_ids[0].startswith("c_")
        assert entry.difficulty == "easy"
        assert entry.source == "synthetic"
    # The generator was called once per sampled chunk.
    assert len(gen.calls) == 3
    # All sampled ids are unique (sample-without-replacement).
    sampled_ids = [e.answer_chunk_ids[0] for e in entries]
    assert len(set(sampled_ids)) == 3


def test_generate_synthetic_qa_caps_at_corpus_size():
    # n bigger than the corpus -> generate one Q per chunk, no more.
    chunks = _chunks(3)
    entries = generate_synthetic_qa(
        chunks=chunks, generator=_ScriptedGenerator(), n=10, rng=random.Random(0)
    )
    assert len(entries) == 3


def test_generate_synthetic_qa_records_provenance_text():
    # answer_texts should hold the chunk text so a downstream judge has
    # a phrasing to match against. This is the slice-09 spec.
    chunks = _chunks(1)
    entries = generate_synthetic_qa(
        chunks=chunks, generator=_ScriptedGenerator(), n=1, rng=random.Random(0)
    )
    assert entries[0].answer_texts == [chunks[0].text]


def test_generate_synthetic_qa_seeded_is_deterministic():
    chunks = _chunks(5)
    seed = 7
    a = generate_synthetic_qa(
        chunks=chunks, generator=_ScriptedGenerator(), n=3, rng=random.Random(seed)
    )
    b = generate_synthetic_qa(
        chunks=chunks, generator=_ScriptedGenerator(), n=3, rng=random.Random(seed)
    )
    assert [e.answer_chunk_ids for e in a] == [e.answer_chunk_ids for e in b]
