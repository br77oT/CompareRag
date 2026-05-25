"""Structure-aware chunker.

Splits structured document Sections into Chunks of approximately
``target_tokens``. Walks the hierarchy:

1. Treat each Section (one heading_path) independently — never merge across.
2. Within a section, split on paragraph boundaries (``\\n\\n``) and merge
   adjacent paragraphs until the cumulative token count would exceed the cap.
3. If a single paragraph itself exceeds the cap, fall back to splitting on
   sentence boundaries and pack sentences until the cap.

Token counting is injected: tests use a cheap whitespace counter; production
ingestion injects tiktoken.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from benchrag.models.chunk import Chunk

TokenCounter = Callable[[str], int]

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Section:
    """A logical region of the source document with a heading path and page."""

    heading_path: list[str]
    text: str
    page: int | None = None


class StructureAwareChunker:
    def __init__(self, target_tokens: int = 512, token_counter: TokenCounter | None = None):
        if target_tokens <= 0:
            raise ValueError("target_tokens must be positive")
        self.target_tokens = target_tokens
        self._count = token_counter or (lambda t: len(t.split()))

    def chunk(self, sections: Sequence[Section], source_path: str | None = None) -> list[Chunk]:
        out: list[Chunk] = []
        for section in sections:
            for piece, token_count in self._split_section(section):
                if not piece:
                    continue
                out.append(
                    Chunk(
                        chunk_id=_chunk_id(section, piece, len(out)),
                        text=piece,
                        heading_path=list(section.heading_path),
                        page=section.page,
                        token_count=token_count,
                        source_path=source_path,
                    )
                )
        return out

    def _split_section(self, section: Section) -> list[tuple[str, int]]:
        text = section.text.strip()
        if not text:
            return []

        units = self._paragraph_units(text)
        return self._pack(units)

    def _paragraph_units(self, text: str) -> list[tuple[str, int]]:
        """Yield (text, token_count) units, breaking long paragraphs into sentences."""
        result: list[tuple[str, int]] = []
        for para in (p.strip() for p in text.split("\n\n")):
            if not para:
                continue
            tokens = self._count(para)
            if tokens <= self.target_tokens:
                result.append((para, tokens))
            else:
                for sent in _SENTENCE_SPLIT.split(para):
                    sent = sent.strip()
                    if sent:
                        result.append((sent, self._count(sent)))
        return result

    def _pack(self, units: list[tuple[str, int]]) -> list[tuple[str, int]]:
        chunks: list[tuple[str, int]] = []
        buf_text: list[str] = []
        buf_tokens = 0
        for unit_text, unit_tokens in units:
            if buf_tokens and buf_tokens + unit_tokens > self.target_tokens:
                chunks.append(("\n\n".join(buf_text), buf_tokens))
                buf_text, buf_tokens = [], 0
            buf_text.append(unit_text)
            buf_tokens += unit_tokens
        if buf_text:
            chunks.append(("\n\n".join(buf_text), buf_tokens))
        return chunks


def _chunk_id(section: Section, text: str, index: int) -> str:
    """Stable, deterministic id from heading + text. Index disambiguates duplicates."""
    key = f"{'/'.join(section.heading_path)}|{section.page}|{index}|{text}"
    return "c_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
