"""Thin Qdrant client wrapper for the walking skeleton + slice-04 sparse path.

Collections now carry two vectors: a named dense ``"dense"`` vector and a
named sparse ``"sparse"`` vector for BM25-style retrieval. Slice 15 will
extract a ``VectorStore`` interface and add cloud backends; for now we talk
to local Qdrant directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from benchrag.models.chunk import Chunk
from benchrag.retrieval.sparse import SparseVector
from benchrag.settings import settings

if TYPE_CHECKING:
    from qdrant_client import QdrantClient


DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


def _client() -> QdrantClient:
    from qdrant_client import QdrantClient

    return QdrantClient(url=settings.qdrant_url)


def ensure_collection(name: str, dimension: int) -> None:
    """Create the collection with both dense and sparse vector slots if missing."""
    from qdrant_client.http.models import (
        Distance,
        SparseVectorParams,
        VectorParams,
    )

    client = _client()
    collections = {c.name for c in client.get_collections().collections}
    if name not in collections:
        client.create_collection(
            collection_name=name,
            vectors_config={
                DENSE_VECTOR_NAME: VectorParams(size=dimension, distance=Distance.COSINE),
            },
            sparse_vectors_config={SPARSE_VECTOR_NAME: SparseVectorParams()},
        )


def upsert_chunks(
    name: str,
    chunks: list[Chunk],
    dense_vectors: list[list[float]],
    sparse_vectors: list[SparseVector] | None = None,
) -> None:
    """Write chunks with both dense and (optionally) sparse vectors.

    ``sparse_vectors`` is optional so callers that haven't built a sparse
    encoder yet (legacy callsites, tests) still work; absent sparse vectors
    means BM25 retrieval over this collection returns nothing until the
    chunks are re-upserted with sparse vectors.
    """
    if not chunks:
        return
    if len(chunks) != len(dense_vectors):
        raise ValueError("chunks and dense_vectors length mismatch")
    if sparse_vectors is not None and len(sparse_vectors) != len(chunks):
        raise ValueError("chunks and sparse_vectors length mismatch")

    from qdrant_client.http.models import PointStruct
    from qdrant_client.http.models import SparseVector as QdrantSparseVector

    client = _client()
    points = []
    for i, (chunk, dvec) in enumerate(zip(chunks, dense_vectors, strict=True)):
        vector: dict[str, Any] = {DENSE_VECTOR_NAME: dvec}
        if sparse_vectors is not None:
            sv = sparse_vectors[i]
            vector[SPARSE_VECTOR_NAME] = QdrantSparseVector(
                indices=sv.indices, values=sv.values
            )
        points.append(
            PointStruct(
                id=_point_id(chunk.chunk_id),
                vector=vector,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "heading_path": chunk.heading_path,
                    "page": chunk.page,
                    "source_path": chunk.source_path,
                    "token_count": chunk.token_count,
                },
            )
        )
    client.upsert(collection_name=name, points=points, wait=True)


def search_dense(name: str, query_vector: list[float], k: int) -> list[dict]:
    from qdrant_client.http.models import NamedVector

    client = _client()
    hits = client.search(
        collection_name=name,
        query_vector=NamedVector(name=DENSE_VECTOR_NAME, vector=query_vector),
        limit=k,
    )
    return [{"score": h.score, **(h.payload or {})} for h in hits]


def search_sparse(name: str, sparse_vector: SparseVector, k: int) -> list[dict]:
    from qdrant_client.http.models import (
        NamedSparseVector,
        SparseVector as QdrantSparseVector,
    )

    client = _client()
    hits = client.search(
        collection_name=name,
        query_vector=NamedSparseVector(
            name=SPARSE_VECTOR_NAME,
            vector=QdrantSparseVector(
                indices=sparse_vector.indices, values=sparse_vector.values
            ),
        ),
        limit=k,
    )
    return [{"score": h.score, **(h.payload or {})} for h in hits]


def delete_collection(name: str) -> None:
    """Drop a collection if it exists; no-op when it doesn't."""
    client = _client()
    collections = {c.name for c in client.get_collections().collections}
    if name in collections:
        client.delete_collection(collection_name=name)


def _point_id(chunk_id: str) -> int:
    """Qdrant point IDs must be int or UUID. Hash chunk_id to a stable 63-bit int."""
    import hashlib

    return int(hashlib.sha1(chunk_id.encode("utf-8")).hexdigest()[:15], 16)
