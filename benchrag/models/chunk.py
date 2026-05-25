"""Chunk model shared across ingestion and retrieval."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A piece of source text plus its provenance back to the document."""

    chunk_id: str
    text: str
    heading_path: list[str] = Field(default_factory=list)
    page: int | None = None
    token_count: int = 0
    source_path: str | None = None
    # Slice 16: short, stable id for the source PDF (sha1 of resolved path).
    # Citation hovers use this to call ``/pdf/{doc_id}/page/{n}/region``
    # without leaking absolute paths in URLs. ``None`` for chunks ingested
    # before slice 16 — the hover popover falls back to a textual snippet.
    doc_id: str | None = None
    # Slice 16: bounding box on the source PDF page, ``[x0, y0, x1, y1]``
    # in PDF canvas units with top-left origin. ``None`` when the parser
    # can't extract it; legacy data also lacks it.
    bbox: list[float] | None = None
