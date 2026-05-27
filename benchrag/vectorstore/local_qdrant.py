"""LocalQdrantStore — talks to a self-hosted Qdrant on ``settings.qdrant_url``.

Extracted from the slice-01 ``benchrag.store.qdrant`` module unchanged in
behaviour: same collection layout (named ``dense`` + ``sparse`` vectors),
same point payload, same upsert / search shape. The only difference is
that the client is now constructable so :class:`QdrantCloudStore` can
share the implementation via subclassing.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

from benchrag.models.chunk import Chunk
from benchrag.retrieval.sparse import SparseVector

if TYPE_CHECKING:
    from qdrant_client import QdrantClient


DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


class LocalQdrantStore:
    """VectorStore backed by a local Qdrant instance."""

    vector_store_id: str = "local_qdrant"

    def __init__(
        self,
        *,
        url: str,
        api_key: str | None = None,
        _client: Any | None = None,
    ):
        self._url = url
        self._api_key = api_key
        # ``_client`` is the injection seam used by tests; production builds
        # construct the client lazily so test runs don't touch network.
        self._client_override = _client

    # ------------------------------------------------------------------ wiring

    def _client(self) -> QdrantClient:
        if self._client_override is not None:
            return self._client_override
        from qdrant_client import QdrantClient

        if self._api_key:
            return QdrantClient(url=self._url, api_key=self._api_key)
        return QdrantClient(url=self._url)

    def native_collection_name(self, logical_name: str) -> str:
        """Qdrant accepts the logical name as-is."""
        return logical_name

    # ----------------------------------------------------------------- methods

    def collection_exists(self, collection: str) -> bool:
        """True iff the native collection is present on the server.

        Used by ``/ingest`` to detect drift between the SQLite
        ``IngestionRun`` cache and the live vector store (e.g. the
        operator wiped the Qdrant volume but kept the metadata DB).
        """
        client = self._client()
        existing = {c.name for c in client.get_collections().collections}
        return self.native_collection_name(collection) in existing

    def ensure_collection(self, collection: str, dimension: int) -> None:
        from qdrant_client.http.models import (
            Distance,
            SparseVectorParams,
            VectorParams,
        )

        client = self._client()
        existing = {c.name for c in client.get_collections().collections}
        name = self.native_collection_name(collection)
        if name in existing:
            return
        client.create_collection(
            collection_name=name,
            vectors_config={
                DENSE_VECTOR_NAME: VectorParams(size=dimension, distance=Distance.COSINE),
            },
            sparse_vectors_config={SPARSE_VECTOR_NAME: SparseVectorParams()},
        )

    def upsert(
        self,
        collection: str,
        chunks: list[Chunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[SparseVector] | None = None,
    ) -> None:
        if not chunks:
            return
        if len(chunks) != len(dense_vectors):
            raise ValueError("chunks and dense_vectors length mismatch")
        if sparse_vectors is not None and len(sparse_vectors) != len(chunks):
            raise ValueError("chunks and sparse_vectors length mismatch")

        from qdrant_client.http.models import PointStruct
        from qdrant_client.http.models import SparseVector as QdrantSparseVector

        client = self._client()
        name = self.native_collection_name(collection)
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
                        # Slice 16: payload carries the source identifier +
                        # page region so the React citation popovers can
                        # request a cropped PNG of the cited area.
                        "doc_id": chunk.doc_id,
                        "bbox": chunk.bbox,
                    },
                )
            )
        client.upsert(collection_name=name, points=points, wait=True)

    def search_dense(
        self, collection: str, query_vector: list[float], k: int
    ) -> list[dict[str, Any]]:
        client = self._client()
        # qdrant-client >=1.15 removed ``.search``; ``.query_points`` is the
        # replacement and takes ``using=<named-vector>`` plus a raw vector.
        resp = client.query_points(
            collection_name=self.native_collection_name(collection),
            query=query_vector,
            using=DENSE_VECTOR_NAME,
            limit=k,
            with_payload=True,
        )
        return [{"score": h.score, **(h.payload or {})} for h in resp.points]

    def search_sparse(
        self, collection: str, sparse_vector: SparseVector, k: int
    ) -> list[dict[str, Any]]:
        from qdrant_client.http.models import SparseVector as QdrantSparseVector

        client = self._client()
        resp = client.query_points(
            collection_name=self.native_collection_name(collection),
            query=QdrantSparseVector(
                indices=sparse_vector.indices, values=sparse_vector.values
            ),
            using=SPARSE_VECTOR_NAME,
            limit=k,
            with_payload=True,
        )
        return [{"score": h.score, **(h.payload or {})} for h in resp.points]

    def list_chunks(self, collection: str) -> list[Chunk]:
        """Reconstruct all chunks in the collection from their payloads.

        Used by the goldens synthesizer (slice 20) so it can reuse the
        chunker output that was already paid for at ingest time. Pages
        through Qdrant's ``scroll`` API; the API contract returns
        ``(records, next_offset)`` with ``None`` when exhausted.
        """
        client = self._client()
        name = self.native_collection_name(collection)
        chunks: list[Chunk] = []
        offset: Any = None
        while True:
            records, next_offset = client.scroll(
                collection_name=name,
                limit=256,
                with_payload=True,
                with_vectors=False,
                offset=offset,
            )
            for rec in records:
                payload = getattr(rec, "payload", None) or {}
                chunk_id = payload.get("chunk_id")
                if not chunk_id:
                    continue
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        text=payload.get("text", ""),
                        heading_path=list(payload.get("heading_path") or []),
                        page=payload.get("page"),
                        token_count=payload.get("token_count") or 0,
                        source_path=payload.get("source_path"),
                        doc_id=payload.get("doc_id"),
                        bbox=payload.get("bbox"),
                    )
                )
            if next_offset is None:
                break
            offset = next_offset
        return chunks

    def delete_collection(self, collection: str) -> None:
        client = self._client()
        name = self.native_collection_name(collection)
        existing = {c.name for c in client.get_collections().collections}
        if name in existing:
            client.delete_collection(collection_name=name)


def _point_id(chunk_id: str) -> int:
    """Qdrant point IDs must be int or UUID. Hash chunk_id to a stable 63-bit int."""
    return int(hashlib.sha1(chunk_id.encode("utf-8")).hexdigest()[:15], 16)
