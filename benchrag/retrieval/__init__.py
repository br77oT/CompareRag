"""Retrieval strategy interface and four implementations.

Slice 04: Retriever axis. Each Retriever returns a uniform ``RetrievalResult``
(hits + per-stage timings + provenance) so downstream code (Trace, eval
harness) can treat them interchangeably.

The four built-in retrievers:

- :class:`DenseRetriever` — bi-encoder dense top-k via Qdrant.
- :class:`BM25Retriever` — sparse lexical retrieval via Qdrant sparse vectors.
- :class:`HybridRetriever` — RRF fusion of Dense and BM25.
- :class:`HybridRerankRetriever` — Hybrid over-retrieves, BGE cross-encoder
  reranks. The cross-encoder is loaded lazily on first request.
"""

from benchrag.retrieval.base import Hit, RetrievalResult, Retriever, StageTiming
from benchrag.retrieval.bm25 import BM25Retriever
from benchrag.retrieval.dense import DenseRetriever
from benchrag.retrieval.fusion import reciprocal_rank_fuse
from benchrag.retrieval.hybrid import HybridRetriever
from benchrag.retrieval.rerank import HybridRerankRetriever
from benchrag.retrieval.sparse import HashedBM25Encoder, SparseVector

__all__ = [
    "BM25Retriever",
    "DenseRetriever",
    "HashedBM25Encoder",
    "Hit",
    "HybridRerankRetriever",
    "HybridRetriever",
    "RetrievalResult",
    "Retriever",
    "SparseVector",
    "StageTiming",
    "reciprocal_rank_fuse",
]
