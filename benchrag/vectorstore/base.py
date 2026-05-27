"""VectorStore Protocol + shared types.

Slice 15 extracts vector-store IO behind a strategy interface so dense /
sparse retrieval can swap between local Qdrant, Qdrant Cloud, and
Pinecone. All concrete implementations live next to this file.

The vector_store id is a bare provider name (no model dimension) — the
three known ids are ``local_qdrant``, ``qdrant_cloud``, ``pinecone``.
:func:`parse_vector_store_id` validates against this set so the API
layer can return a 400 for unknown values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from benchrag.models.chunk import Chunk
from benchrag.retrieval.sparse import SparseVector


class VectorStoreError(RuntimeError):
    """Top-level vector-store failure (HTTP, missing credentials, parse)."""


@dataclass(frozen=True)
class VectorStoreEntry:
    """One row in the ingestion-form dropdown.

    Mirrors :class:`benchrag.embedding.EmbedderEntry` — ``reason`` carries
    the human-readable remediation when ``available`` is ``False``.
    """

    id: str
    label: str
    available: bool
    reason: str = ""


class VectorStore(Protocol):
    """Strategy interface for upsert + dense/sparse retrieval against a backend.

    Each implementation exposes a stable ``vector_store_id`` (the
    dropdown key) and maps the logical collection name
    ``"dataset_{id}__{hash}"`` to its native identifier via
    :meth:`native_collection_name` — Qdrant accepts the logical name
    as-is; Pinecone needs lowercase + dashes.

    Implementations accept the logical name on every method and convert
    internally, so callers (ingest + retrieval) don't need to think
    about per-backend naming rules.
    """

    vector_store_id: str

    def native_collection_name(self, logical_name: str) -> str: ...

    def collection_exists(self, collection: str) -> bool: ...

    def ensure_collection(self, collection: str, dimension: int) -> None: ...

    def upsert(
        self,
        collection: str,
        chunks: list[Chunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[SparseVector] | None = None,
    ) -> None: ...

    def search_dense(
        self, collection: str, query_vector: list[float], k: int
    ) -> list[dict[str, Any]]: ...

    def search_sparse(
        self, collection: str, sparse_vector: SparseVector, k: int
    ) -> list[dict[str, Any]]: ...

    def list_chunks(self, collection: str) -> list[Chunk]: ...

    def delete_collection(self, collection: str) -> None: ...


_KNOWN_PROVIDERS = ("local_qdrant", "qdrant_cloud", "pinecone")


def parse_vector_store_id(vector_store_id: str) -> str:
    """Validate a vector-store id and return the (only) provider component.

    Unlike embedder / generator ids (``provider:model``), vector-store
    ids carry no second axis — the store is wholly determined by the
    provider name. We still expose this helper for symmetry with the
    other axes' parsers and to give the API a clean place to 400 on
    unknown values.
    """
    if not vector_store_id:
        raise ValueError("invalid vector-store id: empty string")
    if vector_store_id not in _KNOWN_PROVIDERS:
        raise ValueError(
            f"unknown vector-store provider {vector_store_id!r}; "
            f"expected one of {_KNOWN_PROVIDERS}"
        )
    return vector_store_id
