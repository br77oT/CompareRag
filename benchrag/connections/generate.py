"""Synthetic connections generator (slice 23).

Mirrors :mod:`benchrag.evals.generate_qa`. Given ingested chunks and a
:class:`~benchrag.generation.base.Generator`, samples chunk *pairs*
without replacement and asks the LLM to articulate an idea per chunk
plus the relationship between them. The response is parsed out of a
``IDEA_A: / IDEA_B: / CONNECTION:`` tagged format — strict JSON was
considered but small instruction-tuned models are unreliable at
emitting valid JSON, and tagged keys give us a forgiving line-based
parser that also degrades to "raw text as claim_summary" if the model
ignores the format.
"""

from __future__ import annotations

import random
from typing import Callable

from benchrag.connections.golden import GoldenConnection, GoldenLink
from benchrag.generation.base import Generator
from benchrag.models.chunk import Chunk


_PROMPT_TEMPLATE = (
    "You are drafting an evaluation entry for a retrieval benchmark's "
    "connections dimension. Read the two chunks below and produce:\n"
    "  - one idea or concept grounded in chunk A,\n"
    "  - one idea or concept grounded in chunk B,\n"
    "  - one short sentence describing how they connect.\n"
    "Return exactly these three lines, with the tags shown:\n"
    "IDEA_A: <idea from chunk A>\n"
    "IDEA_B: <idea from chunk B>\n"
    "CONNECTION: <short sentence on how A and B relate>\n\n"
    "Chunk A:\n{chunk_a}\n\n"
    "Chunk B:\n{chunk_b}"
)


def generate_synthetic_connections(
    *,
    chunks: list[Chunk],
    generator: Generator,
    n: int,
    rng: random.Random | None = None,
    on_progress: Callable[[int, int, GoldenConnection], None] | None = None,
) -> list[GoldenConnection]:
    """Sample ``n`` pairs of chunks and synthesise one connection per pair.

    Sampling is *without replacement* at the chunk level — every chunk
    appears in at most one pair, so an ``n`` greater than
    ``len(chunks) // 2`` is silently capped. Returns ``[]`` when fewer
    than two chunks are available.

    Each generated :class:`GoldenConnection` has exactly one
    :class:`GoldenLink` referencing both source chunks; the model's
    ``CONNECTION:`` line becomes the link's ``claim_summary``. If the
    model ignores the tagged format, the entire raw response falls
    through as the ``claim_summary`` and ``idea_a`` / ``idea_b`` are
    left blank — the operator can still see the connection landed and
    fix it up in the editor.
    """
    if rng is None:
        rng = random.Random()
    max_pairs = len(chunks) // 2
    k = min(n, max_pairs)
    if k == 0:
        return []
    sampled = rng.sample(chunks, k * 2)
    pairs = [(sampled[2 * i], sampled[2 * i + 1]) for i in range(k)]

    entries: list[GoldenConnection] = []
    for i, (chunk_a, chunk_b) in enumerate(pairs):
        messages = [
            {
                "role": "system",
                "content": "You draft evaluation entries for retrieval benchmarks.",
            },
            {
                "role": "user",
                "content": _PROMPT_TEMPLATE.format(
                    chunk_a=chunk_a.text,
                    chunk_b=chunk_b.text,
                ),
            },
        ]
        resp = generator.chat(messages)
        idea_a, idea_b, claim_summary = _parse_tagged(resp.answer or "")
        entry = GoldenConnection(
            id=f"conn-{i + 1:03d}",
            idea_a=idea_a,
            idea_b=idea_b,
            expected_links=[
                GoldenLink(
                    claim_summary=claim_summary,
                    expected_chunk_ids=[chunk_a.chunk_id, chunk_b.chunk_id],
                )
            ],
            notes="synthetic",
        )
        entries.append(entry)
        if on_progress is not None:
            on_progress(i + 1, k, entry)
    return entries


def _parse_tagged(text: str) -> tuple[str, str, str]:
    """Pull IDEA_A / IDEA_B / CONNECTION values out of the tagged answer.

    Falls back to ``("", "", text)`` if the model ignores the format —
    the operator sees the raw text and can rewrite the entry. We don't
    raise on bad shape; one malformed response shouldn't tank an N=10
    synthesis run.
    """
    idea_a = ""
    idea_b = ""
    claim_summary = ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.upper().startswith("IDEA_A:"):
            idea_a = stripped.split(":", 1)[1].strip()
        elif stripped.upper().startswith("IDEA_B:"):
            idea_b = stripped.split(":", 1)[1].strip()
        elif stripped.upper().startswith("CONNECTION:"):
            claim_summary = stripped.split(":", 1)[1].strip()
    if not (idea_a or idea_b or claim_summary):
        return "", "", text.strip()
    return idea_a, idea_b, claim_summary
