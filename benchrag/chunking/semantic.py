"""Paragraph-boundary chunker with a token-budget merge pass.

Per ticket: splits on paragraph boundaries (double-newline or
Docling-detected paragraph break — both surface as ``\\n\\n`` in the
parser output) then merges adjacent paragraphs up to a token budget. No
embedder dependency.

A paragraph that exceeds the budget on its own is emitted as a single
chunk — the semantic variant deliberately keeps paragraph integrity
(unlike the structure-aware chunker, which would sentence-split it).
That asymmetry is what makes the two strategies *different* axes in the
benchmark.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from benchrag.chunking.base import (
    Section,
    TokenCounter,
    canonical_config_id,
)
from benchrag.models.chunk import Chunk


class SemanticChunker:
    def __init__(
        self,
        max_tokens: int = 512,
        token_counter: TokenCounter | None = None,
    ):
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self.max_tokens = max_tokens
        self._count = token_counter or (lambda t: len(t.split()))
        self.chunker_id = canonical_config_id(
            "semantic", {"max_tokens": max_tokens}
        )

    def chunk(
        self, sections: Sequence[Section], source_path: str | None = None
    ) -> list[Chunk]:
        out: list[Chunk] = []
        for section in sections:
            for piece, tokens in self._pack_paragraphs(section):
                if not piece:
                    continue
                out.append(
                    Chunk(
                        chunk_id=_chunk_id(section, piece, len(out)),
                        text=piece,
                        heading_path=list(section.heading_path),
                        page=section.page,
                        token_count=tokens,
                        source_path=source_path,
                        bbox=list(section.bbox) if section.bbox else None,
                    )
                )
        return out

    def _pack_paragraphs(self, section: Section) -> list[tuple[str, int]]:
        text = section.text.strip()
        if not text:
            return []

        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if not paragraphs:
            return []

        out: list[tuple[str, int]] = []
        buf: list[str] = []
        buf_tokens = 0
        for para in paragraphs:
            tokens = self._count(para)
            if buf_tokens and buf_tokens + tokens > self.max_tokens:
                out.append(("\n\n".join(buf), buf_tokens))
                buf, buf_tokens = [], 0
            buf.append(para)
            buf_tokens += tokens
        if buf:
            out.append(("\n\n".join(buf), buf_tokens))
        return out


def _chunk_id(section: Section, text: str, index: int) -> str:
    key = f"semantic|{'/'.join(section.heading_path)}|{section.page}|{index}|{text}"
    return "c_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
