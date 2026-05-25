"""Thin Qdrant client wrapper for the walking skeleton.

Slice 15 extracts a VectorStore interface and adds cloud backends; for now we
talk to local Qdrant directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from benchrag.models.chunk import Chunk
from benchrag.settings import settings

if TYPE_CHECKING:
    from qdrant_client import QdrantClient


def _client() -> QdrantClient:
    from qdrant_client import QdrantClient

    return QdrantClient(url=settings.qdrant_url)


def ensure_collection(name: str, dimension: int) -> None:
    from qdrant_client.http.models import Distance, VectorParams

    client = _client()
    collections = {c.name for c in client.get_collections().collections}
    if name not in collections:
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
        )


def upsert_chunks(name: str, chunks: list[Chunk], vectors: list[list[float]]) -> None:
    if not chunks:
        return
    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors length mismatch")

    from qdrant_client.http.models import PointStruct

    client = _client()
    points = [
        PointStruct(
            id=_point_id(chunk.chunk_id),
            vector=vec,
            payload={
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "heading_path": chunk.heading_path,
                "page": chunk.page,
                "source_path": chunk.source_path,
                "token_count": chunk.token_count,
            },
        )
        for chunk, vec in zip(chunks, vectors, strict=True)
    ]
    client.upsert(collection_name=name, points=points, wait=True)


def search_dense(name: str, query_vector: list[float], k: int) -> list[dict]:
    client = _client()
    hits = client.search(collection_name=name, query_vector=query_vector, limit=k)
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
