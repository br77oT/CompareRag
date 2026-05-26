"""Unit tests for the Retriever strategy interface and its four implementations.

Per the slice-04 ticket: each retriever returns a ``RetrievalResult`` with
``hits``, per-stage ``timings``, and a ``retriever`` provenance tag. Ranking
and fusion are deterministic and unit-tested against fakes here; the FastAPI
wiring is exercised in ``test_api_smoke.py``.
"""

from __future__ import annotations

from benchrag.embedding.base import EmbedResult
from benchrag.retrieval.base import RetrievalResult
from benchrag.retrieval.bm25 import BM25Retriever
from benchrag.retrieval.dense import DenseRetriever
from benchrag.retrieval.fusion import reciprocal_rank_fuse
from benchrag.retrieval.hybrid import HybridRetriever
from benchrag.retrieval.rerank import HybridRerankRetriever
from benchrag.retrieval.sparse import HashedBM25Encoder, SparseVector


# ---- fakes ---------------------------------------------------------------


class FakeDenseEmbedder:
    """Returns a vector whose first element is len(text); enough for routing.

    Slice 08: ``embed_with_usage`` reports ``prompt_tokens = sum(len(t))``
    so cost-propagation tests can assert non-zero tokens flow through the
    retriever stack.
    """

    dimension = 4

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.embed_with_usage(texts).vectors

    def embed_with_usage(self, texts: list[str]) -> EmbedResult:
        return EmbedResult(
            vectors=[[float(len(t)), 0.0, 0.0, 0.0] for t in texts],
            prompt_tokens=sum(len(t) for t in texts),
        )


class FakeSparseEncoder:
    """Returns a sparse vector keyed by ascii-sum buckets."""

    def encode_query(self, text: str) -> SparseVector:
        return SparseVector(indices=[sum(map(ord, text)) % 32], values=[1.0])

    def encode_doc(self, text: str) -> SparseVector:
        return SparseVector(indices=[sum(map(ord, text)) % 32], values=[1.0])


class FakeStore:
    """In-memory store. Holds pre-loaded dense and sparse hit lists per call."""

    def __init__(self, dense_hits=None, sparse_hits=None):
        self._dense_hits = dense_hits or []
        self._sparse_hits = sparse_hits or []
        self.upserted_sparse: list = []
        self.upserted_dense: list = []

    def search_dense(self, collection, query_vector, k):
        return self._dense_hits[:k]

    def search_sparse(self, collection, sparse_vector, k):
        return self._sparse_hits[:k]


class FakeReranker:
    """Returns scores inversely proportional to text length — shorter wins."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [1.0 / (1 + len(text)) for _, text in pairs]


def _hit(
    chunk_id: str,
    score: float,
    text: str = "",
    page=None,
    doc_id: str | None = None,
    bbox: list[float] | None = None,
) -> dict:
    return {
        "chunk_id": chunk_id,
        "text": text or f"text for {chunk_id}",
        "score": score,
        "heading_path": [],
        "page": page,
        "doc_id": doc_id,
        "bbox": bbox,
    }


# ---- DenseRetriever ------------------------------------------------------


def test_dense_retriever_returns_hits_with_timings_and_provenance():
    store = FakeStore(dense_hits=[_hit("c_a", 0.9), _hit("c_b", 0.7), _hit("c_c", 0.6)])
    retriever = DenseRetriever(
        embedder=FakeDenseEmbedder(), store=store, collection="coll"
    )

    result = retriever.retrieve("what is X?", k=2)

    assert isinstance(result, RetrievalResult)
    assert result.retriever == "dense"
    assert [h.chunk_id for h in result.hits] == ["c_a", "c_b"]
    assert [h.score for h in result.hits] == [0.9, 0.7]
    stage_names = [t.stage_name for t in result.timings]
    assert "embed_query" in stage_names and "dense_search" in stage_names
    # Slice 08: query embedder tokens propagate so the query handler can
    # convert to USD via the price table. FakeDenseEmbedder reports
    # sum(len(text)) — for "what is X?" that's 10.
    assert result.prompt_tokens == len("what is X?")


# ---- BM25Retriever -------------------------------------------------------


def test_bm25_retriever_uses_sparse_search_and_reports_provenance():
    store = FakeStore(sparse_hits=[_hit("c_x", 4.2), _hit("c_y", 3.1)])
    retriever = BM25Retriever(
        encoder=FakeSparseEncoder(), store=store, collection="coll"
    )

    result = retriever.retrieve("token soup", k=5)

    assert result.retriever == "bm25"
    assert [h.chunk_id for h in result.hits] == ["c_x", "c_y"]
    stage_names = [t.stage_name for t in result.timings]
    assert "encode_sparse" in stage_names and "sparse_search" in stage_names


# ---- RRF fusion ----------------------------------------------------------


def test_rrf_fuse_blends_two_rankings():
    dense = [_hit("c_a", 0.9), _hit("c_b", 0.8), _hit("c_c", 0.7)]
    sparse = [_hit("c_b", 5.0), _hit("c_d", 4.0), _hit("c_a", 3.0)]

    fused = reciprocal_rank_fuse([dense, sparse], k_param=60)

    # c_b appears at rank 2 in dense and rank 1 in sparse — highest RRF.
    assert fused[0]["chunk_id"] == "c_b"
    chunk_ids = [h["chunk_id"] for h in fused]
    assert chunk_ids == sorted(set(chunk_ids), key=chunk_ids.index)  # dedup
    assert set(chunk_ids) == {"c_a", "c_b", "c_c", "c_d"}


def test_rrf_fuse_preserves_chunk_payload_fields():
    dense = [{"chunk_id": "c_1", "text": "T1", "score": 0.5, "heading_path": ["H"], "page": 3}]
    sparse = [{"chunk_id": "c_1", "text": "T1", "score": 9.9, "heading_path": ["H"], "page": 3}]

    fused = reciprocal_rank_fuse([dense, sparse], k_param=60)

    assert fused[0]["text"] == "T1"
    assert fused[0]["heading_path"] == ["H"]
    assert fused[0]["page"] == 3
    # fused score is the RRF score, not the underlying scores
    assert fused[0]["score"] > 0


def test_rrf_fuse_preserves_doc_id_and_bbox():
    """Slice 16 crop fields must survive fusion so CitationChip can render
    PDF popovers on hybrid and hybrid_rerank results, not just dense / bm25."""
    dense = [
        {
            "chunk_id": "c_1",
            "text": "T1",
            "score": 0.5,
            "heading_path": [],
            "page": 3,
            "doc_id": "dpr",
            "bbox": [10.0, 20.0, 30.0, 40.0],
        }
    ]
    sparse = [
        {
            "chunk_id": "c_1",
            "text": "T1",
            "score": 9.9,
            "heading_path": [],
            "page": 3,
            "doc_id": "dpr",
            "bbox": [10.0, 20.0, 30.0, 40.0],
        }
    ]

    fused = reciprocal_rank_fuse([dense, sparse], k_param=60)

    assert fused[0]["doc_id"] == "dpr"
    assert fused[0]["bbox"] == [10.0, 20.0, 30.0, 40.0]


# ---- HybridRetriever -----------------------------------------------------


def test_hybrid_retriever_fuses_dense_and_bm25():
    dense_store = FakeStore(dense_hits=[_hit("c_a", 0.9), _hit("c_b", 0.7)])
    sparse_store = FakeStore(sparse_hits=[_hit("c_b", 5.0), _hit("c_c", 4.0)])
    # In production both retrievers share the same store; in tests we keep
    # them independent so we can inject different rankings.
    dense = DenseRetriever(
        embedder=FakeDenseEmbedder(), store=dense_store, collection="coll"
    )
    bm25 = BM25Retriever(
        encoder=FakeSparseEncoder(), store=sparse_store, collection="coll"
    )
    hybrid = HybridRetriever(dense=dense, bm25=bm25, candidate_k=20)

    result = hybrid.retrieve("foo", k=3)

    assert result.retriever == "hybrid"
    chunk_ids = [h.chunk_id for h in result.hits]
    assert set(chunk_ids) == {"c_a", "c_b", "c_c"}
    stage_names = [t.stage_name for t in result.timings]
    assert "fuse" in stage_names


# ---- HybridRerankRetriever ----------------------------------------------


def test_hybrid_rerank_loads_model_on_demand_not_at_construction():
    """The cross-encoder must NOT be instantiated until ``retrieve`` runs."""
    calls = {"n": 0}

    def factory():
        calls["n"] += 1
        return FakeReranker()

    dense_store = FakeStore(dense_hits=[_hit("c_a", 0.9)])
    sparse_store = FakeStore(sparse_hits=[_hit("c_a", 5.0)])
    hybrid = HybridRetriever(
        dense=DenseRetriever(
            embedder=FakeDenseEmbedder(), store=dense_store, collection="coll"
        ),
        bm25=BM25Retriever(
            encoder=FakeSparseEncoder(), store=sparse_store, collection="coll"
        ),
        candidate_k=20,
    )
    reranker = HybridRerankRetriever(hybrid=hybrid, model_factory=factory, candidate_k=20)

    # No model load on construction.
    assert calls["n"] == 0

    reranker.retrieve("foo", k=1)
    assert calls["n"] == 1

    # Second call reuses the same instance — cached.
    reranker.retrieve("foo", k=1)
    assert calls["n"] == 1


def test_hybrid_rerank_reorders_hits_by_cross_encoder_score():
    long_text = "x" * 200
    short_text = "x"

    dense_store = FakeStore(
        dense_hits=[
            _hit("c_long", 0.9, text=long_text),
            _hit("c_short", 0.5, text=short_text),
        ]
    )
    sparse_store = FakeStore(sparse_hits=[])

    hybrid = HybridRetriever(
        dense=DenseRetriever(
            embedder=FakeDenseEmbedder(), store=dense_store, collection="coll"
        ),
        bm25=BM25Retriever(
            encoder=FakeSparseEncoder(), store=sparse_store, collection="coll"
        ),
        candidate_k=20,
    )
    reranker = HybridRerankRetriever(
        hybrid=hybrid, model_factory=lambda: FakeReranker(), candidate_k=20
    )

    result = reranker.retrieve("q", k=2)

    assert result.retriever == "hybrid_rerank"
    # FakeReranker prefers shorter text, so c_short rises above c_long.
    assert [h.chunk_id for h in result.hits] == ["c_short", "c_long"]
    stage_names = [t.stage_name for t in result.timings]
    assert "rerank" in stage_names


def test_hybrid_rerank_preserves_doc_id_and_bbox():
    """Slice 16 crop fields must survive both fusion and rerank so the
    hybrid_rerank column's CitationChip can render PDF popovers."""
    dense_store = FakeStore(
        dense_hits=[
            _hit("c_a", 0.9, doc_id="dpr", bbox=[1.0, 2.0, 3.0, 4.0]),
        ]
    )
    sparse_store = FakeStore(
        sparse_hits=[
            _hit("c_a", 5.0, doc_id="dpr", bbox=[1.0, 2.0, 3.0, 4.0]),
        ]
    )
    hybrid = HybridRetriever(
        dense=DenseRetriever(
            embedder=FakeDenseEmbedder(), store=dense_store, collection="coll"
        ),
        bm25=BM25Retriever(
            encoder=FakeSparseEncoder(), store=sparse_store, collection="coll"
        ),
        candidate_k=20,
    )
    reranker = HybridRerankRetriever(
        hybrid=hybrid, model_factory=lambda: FakeReranker(), candidate_k=20
    )

    result = reranker.retrieve("q", k=1)

    assert result.hits[0].doc_id == "dpr"
    assert result.hits[0].bbox == [1.0, 2.0, 3.0, 4.0]


# ---- Sparse encoder ------------------------------------------------------


def test_hashed_bm25_encoder_produces_deterministic_vectors():
    enc = HashedBM25Encoder(num_buckets=1024)
    a = enc.encode_doc("attention is all you need")
    b = enc.encode_doc("attention is all you need")

    assert a.indices == b.indices
    assert a.values == b.values
    assert len(a.indices) == len(a.values)
    assert all(0 <= i < 1024 for i in a.indices)
    assert all(v > 0 for v in a.values)


def test_hashed_bm25_encoder_empty_text_returns_empty_vector():
    enc = HashedBM25Encoder(num_buckets=1024)
    v = enc.encode_doc("")
    assert v.indices == []
    assert v.values == []


# ---- RetrievalResult shape uniformity -----------------------------------


def test_all_retrievers_return_identical_result_shape():
    """All four retrievers expose the same ``RetrievalResult`` model."""
    dense_store = FakeStore(dense_hits=[_hit("c_a", 0.9)])
    sparse_store = FakeStore(sparse_hits=[_hit("c_a", 1.0)])

    dense = DenseRetriever(
        embedder=FakeDenseEmbedder(), store=dense_store, collection="coll"
    )
    bm25 = BM25Retriever(
        encoder=FakeSparseEncoder(), store=sparse_store, collection="coll"
    )
    hybrid = HybridRetriever(dense=dense, bm25=bm25, candidate_k=20)
    rerank = HybridRerankRetriever(
        hybrid=hybrid, model_factory=lambda: FakeReranker(), candidate_k=20
    )

    for r, expected_name in [
        (dense, "dense"),
        (bm25, "bm25"),
        (hybrid, "hybrid"),
        (rerank, "hybrid_rerank"),
    ]:
        result = r.retrieve("q", k=1)
        assert isinstance(result, RetrievalResult)
        assert result.retriever == expected_name
        # Same hit fields, same timing fields.
        h = result.hits[0]
        assert hasattr(h, "chunk_id") and hasattr(h, "score") and hasattr(h, "text")
        for t in result.timings:
            assert isinstance(t.duration_ms, int) and t.duration_ms >= 0
            assert isinstance(t.stage_name, str)
