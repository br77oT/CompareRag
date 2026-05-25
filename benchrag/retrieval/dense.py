"""Dense (bi-encoder) retrieval. Wraps the existing Qdrant dense path."""

from __future__ import annotations

from typing import Any, Protocol

from benchrag.retrieval.base import (
    RetrievalResult,
    StageTiming,
    hit_from_payload,
    time_stage,
)


class _Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class _Store(Protocol):
    def search_dense(
        self, collection: str, query_vector: list[float], k: int
    ) -> list[dict[str, Any]]: ...


class DenseRetriever:
    name = "dense"

    def __init__(self, *, embedder: _Embedder, store: _Store, collection: str):
        self.embedder = embedder
        self.store = store
        self.collection = collection

    def retrieve(self, query: str, k: int) -> RetrievalResult:
        timings: list[StageTiming] = []
        with time_stage("embed_query", timings):
            qvec = self.embedder.embed([query])[0]
        with time_stage("dense_search", timings):
            raw = self.store.search_dense(self.collection, qvec, k=k)
        return RetrievalResult(
            retriever=self.name,
            hits=[hit_from_payload(h) for h in raw],
            timings=timings,
        )
