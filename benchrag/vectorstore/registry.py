"""VectorStore registry — what's available, how to build it.

Mirrors :class:`benchrag.embedding.EmbedderRegistry`. Local Qdrant is
always available (the operator runs it via ``docker compose``); cloud
backends are gated on env vars:

- ``QDRANT_CLOUD_URL`` + ``QDRANT_CLOUD_API_KEY`` -> qdrant_cloud
- ``PINECONE_API_KEY`` + ``PINECONE_ENVIRONMENT`` -> pinecone

The sweep planner (slice 12) consumes :meth:`available` to decide
which axis values to surface in the multi-select; the API layer uses
:meth:`build` to materialise a store for a chosen id.
"""

from __future__ import annotations

import os

from benchrag.settings import settings
from benchrag.vectorstore.base import (
    VectorStore,
    VectorStoreEntry,
    VectorStoreError,
    parse_vector_store_id,
)
from benchrag.vectorstore.local_qdrant import LocalQdrantStore
from benchrag.vectorstore.pinecone import PineconeStore
from benchrag.vectorstore.qdrant_cloud import QdrantCloudStore


class VectorStoreRegistry:
    """Compute vector-store availability and build concrete instances."""

    def __init__(self, *, env: dict[str, str] | None = None):
        self._env = env if env is not None else dict(os.environ)

    def available(self) -> list[VectorStoreEntry]:
        entries: list[VectorStoreEntry] = []

        entries.append(
            VectorStoreEntry(
                id="local_qdrant",
                label="Local Qdrant (docker compose)",
                available=True,
            )
        )

        cloud_url = self._env.get("QDRANT_CLOUD_URL") or ""
        cloud_key = self._env.get("QDRANT_CLOUD_API_KEY") or ""
        if cloud_url and cloud_key:
            entries.append(
                VectorStoreEntry(
                    id="qdrant_cloud",
                    label="Qdrant Cloud",
                    available=True,
                )
            )
        else:
            missing = [
                name
                for name, val in (
                    ("QDRANT_CLOUD_URL", cloud_url),
                    ("QDRANT_CLOUD_API_KEY", cloud_key),
                )
                if not val
            ]
            entries.append(
                VectorStoreEntry(
                    id="qdrant_cloud",
                    label="Qdrant Cloud",
                    available=False,
                    reason=f"set {' and '.join(missing)} to enable",
                )
            )

        pinecone_key = self._env.get("PINECONE_API_KEY") or ""
        pinecone_env = self._env.get("PINECONE_ENVIRONMENT") or ""
        if pinecone_key and pinecone_env:
            entries.append(
                VectorStoreEntry(
                    id="pinecone",
                    label="Pinecone (serverless)",
                    available=True,
                )
            )
        else:
            missing = [
                name
                for name, val in (
                    ("PINECONE_API_KEY", pinecone_key),
                    ("PINECONE_ENVIRONMENT", pinecone_env),
                )
                if not val
            ]
            entries.append(
                VectorStoreEntry(
                    id="pinecone",
                    label="Pinecone (serverless)",
                    available=False,
                    reason=f"set {' and '.join(missing)} to enable",
                )
            )

        return entries

    def build(self, vector_store_id: str) -> VectorStore:
        try:
            provider = parse_vector_store_id(vector_store_id)
        except ValueError as exc:
            raise VectorStoreError(str(exc)) from exc

        if provider == "local_qdrant":
            return LocalQdrantStore(url=settings.qdrant_url)
        if provider == "qdrant_cloud":
            url = self._env.get("QDRANT_CLOUD_URL") or ""
            key = self._env.get("QDRANT_CLOUD_API_KEY") or ""
            if not url or not key:
                raise VectorStoreError(
                    "cannot build qdrant_cloud: "
                    "QDRANT_CLOUD_URL and QDRANT_CLOUD_API_KEY must be set"
                )
            return QdrantCloudStore(url=url, api_key=key)
        if provider == "pinecone":
            key = self._env.get("PINECONE_API_KEY") or ""
            env = self._env.get("PINECONE_ENVIRONMENT") or ""
            if not key or not env:
                raise VectorStoreError(
                    "cannot build pinecone: "
                    "PINECONE_API_KEY and PINECONE_ENVIRONMENT must be set"
                )
            cloud = self._env.get("PINECONE_CLOUD") or "aws"
            return PineconeStore(api_key=key, environment=env, cloud=cloud)
        raise VectorStoreError(f"unknown vector-store provider: {provider}")
