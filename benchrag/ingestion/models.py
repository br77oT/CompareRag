"""Pydantic models for ingestion-side persistence."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

IngestionStatus = Literal["running", "done", "failed"]


class IngestionRun(BaseModel):
    """One execution of the parser -> chunker -> embedder -> Qdrant pipeline.

    Per ADR 0002, one row per ``(dataset, parser, chunker, embedder)``
    tuple. The ``content_hash`` is the dedup key — a second ingest of the
    same tuple looks up the existing row instead of re-running.
    """

    id: int
    dataset_id: int
    parser: str
    chunker_id: str
    embedder_id: str
    content_hash: str
    collection_name: str
    status: IngestionStatus
    # Per-stage durations in milliseconds; keys today: "parse", "chunk", "embed".
    timings: dict[str, float] = Field(default_factory=dict)
    chunks_ingested: int = 0
    created_at: float
