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
