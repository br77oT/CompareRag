"""Claim adjudication service (slice 14).

Retrieves broadly for the claim, asks the generator for a structured
:class:`ClaimVerdict`, validates, returns. A malformed or
schema-failing response collapses to ``Stance.NO_EVIDENCE`` with an
empty evidence list — the operator sees "the model couldn't produce
a structured verdict" rather than a 500.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from benchrag.claims.models import ClaimVerdict, Stance
from benchrag.generation.base import Generator
from benchrag.generation.structured import parse_structured
from benchrag.retrieval.base import Hit, RetrievalResult


class _Retriever(Protocol):
    def retrieve(self, query: str, *, k: int) -> RetrievalResult: ...


_SYSTEM_PROMPT = (
    "You are adjudicating a single claim against a corpus. Return a "
    "single JSON object matching this shape:\n"
    "{\n"
    '  "claim": "<the original claim>",\n'
    '  "stance": "supported" | "refuted" | "mixed" | "no_evidence",\n'
    '  "confidence": 0.0-1.0,\n'
    '  "rationale": "1-3 sentence summary",\n'
    '  "evidence": [{"chunk_id": "...", "quote": "...", '
    '"label": "support" | "refute" | "neutral"}]\n'
    "}\n"
    "Cite only chunk ids that appear in the sources. Do not include any "
    "text outside the JSON."
)


def _format_chunks(hits: list[Hit]) -> str:
    return "\n".join(f"[{h.chunk_id}] {h.text}" for h in hits)


@dataclass
class ClaimService:
    """Pulls retrieval + generation together to emit a validated verdict."""

    retriever: _Retriever
    generator: Generator
    k: int = 8

    def analyze(self, claim: str) -> ClaimVerdict:
        result = self.retriever.retrieve(claim, k=self.k)
        prompt = (
            f"Claim: {claim}\n\nSources:\n{_format_chunks(result.hits)}\n"
        )
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        resp = self.generator.chat(messages)
        parsed = parse_structured(resp.answer, ClaimVerdict)
        if parsed is None:
            return ClaimVerdict(
                claim=claim,
                stance=Stance.NO_EVIDENCE,
                confidence=0.0,
                rationale="",
                evidence=[],
            )
        return parsed
