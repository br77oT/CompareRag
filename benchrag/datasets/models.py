"""Pydantic model for a ``Dataset`` row."""

from __future__ import annotations

from pydantic import BaseModel


class Dataset(BaseModel):
    id: int
    name: str
    corpus_path: str
    created_at: float
    # Embedder id this dataset was ingested with (slice 06). Empty string
    # means "no ingest has happened yet" — the first ingest pins it so
    # subsequent queries embed identically.
    embedder: str = ""
