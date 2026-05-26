"""Connection analysis service (slice 14).

Retrieves evidence for idea A, idea B, and the combined query; asks
the configured :class:`~benchrag.generation.base.Generator` for a
:class:`ConnectionReport`; validates with Pydantic and returns the
report. A malformed response collapses to an empty report with
``no_connection_found=True`` rather than crashing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from benchrag.connections.models import ConnectionReport
from benchrag.generation.base import Generator
from benchrag.generation.structured import parse_structured
from benchrag.retrieval.base import Hit, RetrievalResult


class _Retriever(Protocol):
    def retrieve(self, query: str, *, k: int) -> RetrievalResult: ...


_SYSTEM_PROMPT = (
    "You are an analyst identifying relationships between two ideas in a "
    "corpus. Return a single JSON object matching this shape:\n"
    "{\n"
    '  "idea_a": "...",\n'
    '  "idea_b": "...",\n'
    '  "links": [\n'
    '    {"claim": "1-sentence description", "confidence": 0.0-1.0, '
    '"evidence": [{"chunk_id": "...", "quote": "..."}]}\n'
    "  ],\n"
    '  "no_connection_found": false\n'
    "}\n"
    "Cite only chunk ids that appear in the sources. If the corpus does "
    "not connect the ideas, return an empty links array and set "
    "no_connection_found to true. Do not include any text outside the JSON."
)


def _format_chunks(hits: list[Hit]) -> str:
    return "\n".join(f"[{h.chunk_id}] {h.text}" for h in hits)


@dataclass
class ConnectionService:
    """Pulls retrieval + generation together to emit a validated report."""

    retriever: _Retriever
    generator: Generator
    k: int = 8

    def analyze(self, idea_a: str, idea_b: str) -> ConnectionReport:
        """Return a Pydantic-validated :class:`ConnectionReport`.

        Three retrieval calls (A, B, combined) — their hits are
        deduped by ``chunk_id`` so the same passage isn't repeated in
        the prompt — then one structured-output call.
        """
        hits = self._gather_hits(idea_a, idea_b)
        prompt = (
            f"Idea A: {idea_a}\n"
            f"Idea B: {idea_b}\n\n"
            f"Sources:\n{_format_chunks(hits)}\n"
        )
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        resp = self.generator.chat(messages)
        parsed = parse_structured(resp.answer, ConnectionReport)
        if parsed is None:
            return ConnectionReport(
                idea_a=idea_a,
                idea_b=idea_b,
                links=[],
                no_connection_found=True,
            )
        return parsed

    def _gather_hits(self, idea_a: str, idea_b: str) -> list[Hit]:
        queries = [idea_a, idea_b, f"{idea_a} {idea_b}"]
        seen: dict[str, Hit] = {}
        for q in queries:
            result = self.retriever.retrieve(q, k=self.k)
            for h in result.hits:
                if h.chunk_id and h.chunk_id not in seen:
                    seen[h.chunk_id] = h
        return list(seen.values())
