"""QdrantCloudStore — talks to a managed Qdrant Cloud cluster.

Identical wire protocol to :class:`LocalQdrantStore`; the only
operational difference is auth (cluster URL + API key) so we inherit
behaviour and just override the ``vector_store_id`` constant. Keeping
them as separate classes lets the registry / UI distinguish "the box
on the operator's laptop" from "the cloud cluster the operator pays
for" even though the wire format is the same.
"""

from __future__ import annotations

from typing import Any

from benchrag.vectorstore.local_qdrant import LocalQdrantStore


class QdrantCloudStore(LocalQdrantStore):
    """VectorStore backed by Qdrant Cloud (URL + API key)."""

    vector_store_id: str = "qdrant_cloud"

    def __init__(
        self,
        *,
        url: str,
        api_key: str,
        _client: Any | None = None,
    ):
        super().__init__(url=url, api_key=api_key, _client=_client)
