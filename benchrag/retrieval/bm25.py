"""BM25 (sparse lexical) retrieval against Qdrant sparse vectors."""

from __future__ import annotations

from typing import Any, Protocol

from benchrag.retrieval.base import (
    RetrievalResult,
    StageTiming,
    hit_from_payload,
    time_stage,
)
from benchrag.retrieval.sparse import SparseVector


class _SparseEncoder(Protocol):
    def encode_query(self, text: str) -> SparseVector: ...


class _Store(Protocol):
    def search_sparse(
        self, collection: str, sparse_vector: SparseVector, k: int
    ) -> list[dict[str, Any]]: ...


class BM25Retriever:
    name = "bm25"

    def __init__(self, *, encoder: _SparseEncoder, store: _Store, collection: str):
        self.encoder = encoder
        self.store = store
        self.collection = collection

    def retrieve(self, query: str, k: int) -> RetrievalResult:
        timings: list[StageTiming] = []
        with time_stage("encode_sparse", timings):
            qvec = self.encoder.encode_query(query)
        with time_stage("sparse_search", timings):
            raw = self.store.search_sparse(self.collection, qvec, k=k)
        return RetrievalResult(
            retriever=self.name,
            hits=[hit_from_payload(h) for h in raw],
            timings=timings,
        )
