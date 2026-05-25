"""Retriever interface + shared result types.

All four retrievers return the same ``RetrievalResult`` model so the rest of
the pipeline (Trace, eval harness, leaderboard) doesn't care which strategy
produced the hits.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator, Protocol

from pydantic import BaseModel, Field


class Hit(BaseModel):
    """One retrieved chunk with its score and provenance fields.

    Slice 16: ``doc_id`` + ``bbox`` ride along on the payload so the
    React citation popovers can call ``/pdf/{doc_id}/page/{n}/region``
    without a second round trip. Both ``None`` for legacy chunks.
    """

    chunk_id: str
    text: str
    score: float
    heading_path: list[str] = Field(default_factory=list)
    page: int | None = None
    doc_id: str | None = None
    bbox: list[float] | None = None


class StageTiming(BaseModel):
    """A single retrieval sub-stage's wall-clock cost (e.g. embed_query, fuse)."""

    stage_name: str
    duration_ms: int


class RetrievalResult(BaseModel):
    """The uniform shape returned by every Retriever implementation.

    Slice 08: ``prompt_tokens`` records the embedder token count used to
    embed the query. BM25 contributes 0; Dense / Hybrid / HybridRerank
    each carry the cloud embedder's billed input-token count when one
    is in use. The query handler converts this to USD via the static
    price table.
    """

    retriever: str
    hits: list[Hit]
    timings: list[StageTiming] = Field(default_factory=list)
    prompt_tokens: int = 0


class Retriever(Protocol):
    """Strategy interface. Concrete implementations live next to this file."""

    name: str

    def retrieve(self, query: str, k: int) -> RetrievalResult: ...


@contextmanager
def time_stage(name: str, sink: list[StageTiming]) -> Iterator[None]:
    """Record the duration of a block into ``sink`` as a :class:`StageTiming`."""
    started = time.perf_counter()
    try:
        yield
    finally:
        duration_ms = int((time.perf_counter() - started) * 1000)
        sink.append(StageTiming(stage_name=name, duration_ms=duration_ms))


def hit_from_payload(payload: dict) -> Hit:
    """Build a :class:`Hit` from a Qdrant hit / fake hit payload dict."""
    return Hit(
        chunk_id=payload.get("chunk_id", ""),
        text=payload.get("text", ""),
        score=float(payload.get("score", 0.0)),
        heading_path=payload.get("heading_path") or [],
        page=payload.get("page"),
        doc_id=payload.get("doc_id"),
        bbox=payload.get("bbox"),
    )
