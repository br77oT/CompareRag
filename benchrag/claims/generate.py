"""Synthetic claims generator (slice 23).

Mirrors :mod:`benchrag.evals.generate_qa`. Samples chunks, asks the LLM
for one factual claim that the chunk supports, and emits a
:class:`GoldenClaim` with ``expected_stance="supported"`` plus a single
``expected_evidence`` pointing back at the source chunk.

Refute / mixed / no_evidence cases stay hand-authored — synthesising
them well requires either contradiction-aware prompting or paired
corpora, both out of scope for the one-click bootstrap flow.
"""

from __future__ import annotations

import random
from typing import Callable

from benchrag.claims.golden import GoldenClaim, GoldenEvidence
from benchrag.generation.base import Generator
from benchrag.models.chunk import Chunk


_PROMPT_TEMPLATE = (
    "You are drafting an evaluation entry for a retrieval benchmark's "
    "claims dimension. Read the chunk below and write ONE specific "
    "factual claim that the chunk directly supports. The claim must "
    "be a declarative sentence (not a question) and must be checkable "
    "from this chunk alone. Return only the claim, no extra commentary.\n\n"
    "Chunk:\n{chunk_text}"
)


def generate_synthetic_claims(
    *,
    chunks: list[Chunk],
    generator: Generator,
    n: int,
    rng: random.Random | None = None,
    on_progress: Callable[[int, int, GoldenClaim], None] | None = None,
) -> list[GoldenClaim]:
    """Sample ``n`` chunks and synthesise one supported claim per chunk."""
    if rng is None:
        rng = random.Random()
    k = min(n, len(chunks))
    if k == 0:
        return []
    sampled = rng.sample(chunks, k)

    entries: list[GoldenClaim] = []
    for i, chunk in enumerate(sampled):
        messages = [
            {
                "role": "system",
                "content": "You draft evaluation entries for retrieval benchmarks.",
            },
            {
                "role": "user",
                "content": _PROMPT_TEMPLATE.format(chunk_text=chunk.text),
            },
        ]
        resp = generator.chat(messages)
        claim = (resp.answer or "").strip()
        entry = GoldenClaim(
            id=f"claim-{i + 1:03d}",
            claim=claim,
            expected_stance="supported",
            expected_evidence=[
                GoldenEvidence(chunk_id=chunk.chunk_id, label="support"),
            ],
            notes="synthetic",
        )
        entries.append(entry)
        if on_progress is not None:
            on_progress(i + 1, k, entry)
    return entries
