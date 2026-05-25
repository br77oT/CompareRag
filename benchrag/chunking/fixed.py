"""Fixed-size sliding-window chunker.

Concatenates all section text and splits it into windows of ``size`` tokens
with ``overlap`` tokens shared between adjacent windows. Structure-agnostic
on purpose — this is the strawman baseline the structure-aware variant is
supposed to outperform on retrieval evals.

Token boundaries are taken from the injected ``TokenCounter`` for token
counts but the actual split happens on whitespace so the resulting chunks
remain human-readable. tiktoken-faithful splitting would need a tokenizer
in the chunker; for the v1 baseline whitespace is honest enough.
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


class FixedTokenChunker:
    def __init__(
        self,
        size: int = 512,
        overlap: int = 64,
        token_counter: TokenCounter | None = None,
    ):
        if size <= 0:
            raise ValueError("size must be positive")
        if overlap < 0:
            raise ValueError("overlap must be non-negative")
        if overlap >= size:
            raise ValueError("overlap must be less than size")
        self.size = size
        self.overlap = overlap
        self._count = token_counter or (lambda t: len(t.split()))
        self.chunker_id = canonical_config_id(
            "fixed", {"size": size, "overlap": overlap}
        )

    def chunk(
        self, sections: Sequence[Section], source_path: str | None = None
    ) -> list[Chunk]:
        if not sections:
            return []

        # Concatenate all section text; remember per-token which section it
        # came from so each chunk can carry a representative heading/page.
        words: list[str] = []
        token_source: list[Section] = []
        for section in sections:
            text = section.text.strip()
            if not text:
                continue
            for tok in text.split():
                words.append(tok)
                token_source.append(section)

        if not words:
            return []

        stride = self.size - self.overlap
        out: list[Chunk] = []
        for start in range(0, len(words), stride):
            window = words[start : start + self.size]
            if not window:
                break
            text = " ".join(window)
            origin = token_source[start]
            out.append(
                Chunk(
                    chunk_id=_chunk_id(text, len(out)),
                    text=text,
                    heading_path=list(origin.heading_path),
                    page=origin.page,
                    token_count=self._count(text),
                    source_path=source_path,
                    bbox=list(origin.bbox) if origin.bbox else None,
                )
            )
            if start + self.size >= len(words):
                break
        return out


def _chunk_id(text: str, index: int) -> str:
    key = f"fixed|{index}|{text}"
    return "c_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
