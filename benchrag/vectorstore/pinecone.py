"""PineconeStore — talks to Pinecone's REST API via plain ``httpx``.

We don't pull in the official ``pinecone-client`` SDK because (a) it
adds a heavy dependency tree for what is a thin HTTP boundary in this
project and (b) the official SDK's surface has been re-shaped twice in
2024–2025 (control plane / data plane split, host discovery). The REST
API is stable across those re-shapes.

The host for a Pinecone index is returned by the control-plane
``GET /indexes/{name}`` call; we cache it per-store-instance so the
upsert / query path doesn't re-resolve. Pinecone serverless indexes
support sparse vectors via the ``sparse_values`` field on upsert and
``sparse_vector`` on query — the wire shape mirrors Qdrant closely
enough that the same chunk payload travels cleanly.

Naming: Pinecone allows lowercase alphanumerics + dashes. The
content-addressed logical name ``dataset_7__abc123`` contains
underscores and (sometimes) uppercase hex digits when SHA1 collides
with the upper case range — we map underscores → dashes and lower-
case everything in :meth:`native_collection_name` so the same logical
name lands at a deterministic Pinecone index identifier.
"""

from __future__ import annotations

import re
from typing import Any

import httpx

from benchrag.models.chunk import Chunk
from benchrag.retrieval.sparse import SparseVector
from benchrag.vectorstore.base import VectorStoreError


PINECONE_CONTROL_BASE_URL = "https://api.pinecone.io"


class PineconeError(VectorStoreError):
    """Pinecone HTTP / parse failure."""


class PineconeStore:
    """VectorStore backed by Pinecone serverless."""

    vector_store_id: str = "pinecone"

    def __init__(
        self,
        *,
        api_key: str,
        environment: str,
        cloud: str = "aws",
        client: httpx.Client | None = None,
        timeout_s: float = 60.0,
    ):
        self._api_key = api_key
        self._environment = environment
        self._cloud = cloud
        self._client = client
        self._timeout_s = timeout_s
        # Host per index name, resolved lazily on first use.
        self._host_cache: dict[str, str] = {}

    # ----------------------------------------------------------------- naming

    def native_collection_name(self, logical_name: str) -> str:
        """Map ``dataset_7__abc`` -> ``dataset-7--abc``.

        Pinecone index names are RFC 1123-ish: lowercase alphanumeric +
        dashes. Anything outside ``[a-z0-9-]`` gets coerced to a dash.
        """
        return re.sub(r"[^a-z0-9-]", "-", logical_name.lower())

    # -------------------------------------------------------------- transport

    def _http(self) -> httpx.Client:
        """Return the HTTP client; always called with absolute URLs.

        Tests inject ``client`` (a ``MockTransport``-backed ``httpx.Client``
        without a base_url); production builds construct ad-hoc. Always
        passing absolute URLs keeps both paths happy.
        """
        if self._client is not None:
            return self._client
        return httpx.Client(timeout=self._timeout_s)

    def _control_url(self, path: str) -> str:
        return f"{PINECONE_CONTROL_BASE_URL.rstrip('/')}{path}"

    def _headers(self) -> dict[str, str]:
        return {"Api-Key": self._api_key, "Content-Type": "application/json"}

    # ------------------------------------------------------------ index host

    def _describe(self, native: str) -> dict | None:
        """Return the control-plane description for ``native`` or ``None``."""
        try:
            resp = self._http().get(
                self._control_url(f"/indexes/{native}"), headers=self._headers()
            )
        except httpx.HTTPError as exc:
            raise PineconeError(f"failed to reach Pinecone: {exc}") from exc
        if resp.status_code == 404:
            return None
        if resp.status_code >= 400:
            raise PineconeError(f"pinecone {resp.status_code}: {resp.text}")
        try:
            return resp.json()
        except ValueError as exc:
            raise PineconeError(f"malformed pinecone response: {exc}") from exc

    def _host_for(self, native: str) -> str:
        if native in self._host_cache:
            return self._host_cache[native]
        desc = self._describe(native)
        if desc is None:
            raise PineconeError(f"pinecone index not found: {native}")
        host = desc.get("host")
        if not host:
            raise PineconeError(f"pinecone describe omitted host: {desc!r}")
        url = f"https://{host}" if not host.startswith("http") else host
        self._host_cache[native] = url
        return url

    # ----------------------------------------------------------------- methods

    def collection_exists(self, collection: str) -> bool:
        """True iff the native index exists on Pinecone.

        Wraps the control-plane describe (single GET); 404 from describe
        means the index has been dropped, anything else propagates.
        """
        native = self.native_collection_name(collection)
        return self._describe(native) is not None

    def ensure_collection(self, collection: str, dimension: int) -> None:
        native = self.native_collection_name(collection)
        if self._describe(native) is not None:
            return
        payload = {
            "name": native,
            "dimension": dimension,
            "metric": "cosine",
            "spec": {
                "serverless": {
                    "cloud": self._cloud,
                    "region": self._environment,
                }
            },
        }
        try:
            resp = self._http().post(
                self._control_url("/indexes"),
                json=payload,
                headers=self._headers(),
            )
        except httpx.HTTPError as exc:
            raise PineconeError(f"failed to reach Pinecone: {exc}") from exc
        if resp.status_code >= 400:
            raise PineconeError(f"pinecone {resp.status_code}: {resp.text}")
        try:
            desc = resp.json()
        except ValueError as exc:
            raise PineconeError(f"malformed pinecone response: {exc}") from exc
        host = desc.get("host")
        if host:
            url = f"https://{host}" if not host.startswith("http") else host
            self._host_cache[native] = url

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

        native = self.native_collection_name(collection)
        host = self._host_for(native)
        vectors: list[dict[str, Any]] = []
        for i, (chunk, dvec) in enumerate(zip(chunks, dense_vectors, strict=True)):
            row: dict[str, Any] = {
                "id": chunk.chunk_id,
                "values": dvec,
                "metadata": _chunk_metadata(chunk),
            }
            if sparse_vectors is not None:
                sv = sparse_vectors[i]
                row["sparse_values"] = {
                    "indices": list(sv.indices),
                    "values": list(sv.values),
                }
            vectors.append(row)

        try:
            resp = self._http().post(
                f"{host}/vectors/upsert",
                json={"vectors": vectors},
                headers=self._headers(),
            )
        except httpx.HTTPError as exc:
            raise PineconeError(f"failed to reach Pinecone: {exc}") from exc
        if resp.status_code >= 400:
            raise PineconeError(f"pinecone {resp.status_code}: {resp.text}")

    def search_dense(
        self, collection: str, query_vector: list[float], k: int
    ) -> list[dict[str, Any]]:
        return self._query(collection, k=k, vector=query_vector, sparse=None)

    def search_sparse(
        self, collection: str, sparse_vector: SparseVector, k: int
    ) -> list[dict[str, Any]]:
        return self._query(collection, k=k, vector=None, sparse=sparse_vector)

    def _query(
        self,
        collection: str,
        *,
        k: int,
        vector: list[float] | None,
        sparse: SparseVector | None,
    ) -> list[dict[str, Any]]:
        native = self.native_collection_name(collection)
        host = self._host_for(native)
        body: dict[str, Any] = {"top_k": k, "include_metadata": True}
        if vector is not None:
            body["vector"] = vector
        if sparse is not None:
            body["sparse_vector"] = {
                "indices": list(sparse.indices),
                "values": list(sparse.values),
            }
        try:
            resp = self._http().post(
                f"{host}/query", json=body, headers=self._headers()
            )
        except httpx.HTTPError as exc:
            raise PineconeError(f"failed to reach Pinecone: {exc}") from exc
        if resp.status_code >= 400:
            raise PineconeError(f"pinecone {resp.status_code}: {resp.text}")
        try:
            data = resp.json()
        except ValueError as exc:
            raise PineconeError(f"malformed pinecone response: {exc}") from exc
        out: list[dict[str, Any]] = []
        for match in data.get("matches", []):
            meta = match.get("metadata") or {}
            out.append({"score": match.get("score", 0.0), **meta})
        return out

    def list_chunks(self, collection: str) -> list[Chunk]:
        """List + fetch every vector and reconstruct chunks from metadata.

        Pinecone has no single "scroll" endpoint; ``GET /vectors/list``
        returns a paginated stream of vector ids, then
        ``GET /vectors/fetch?ids=...`` returns metadata for those ids.
        Used by the slice-20 goldens synthesizer so it can reuse the
        chunker output rather than re-parse the corpus folder.
        """
        native = self.native_collection_name(collection)
        host = self._host_for(native)
        chunks: list[Chunk] = []
        next_token: str | None = None
        while True:
            list_params: dict[str, Any] = {"limit": 100}
            if next_token:
                list_params["paginationToken"] = next_token
            try:
                list_resp = self._http().get(
                    f"{host}/vectors/list",
                    params=list_params,
                    headers=self._headers(),
                )
            except httpx.HTTPError as exc:
                raise PineconeError(f"failed to reach Pinecone: {exc}") from exc
            if list_resp.status_code >= 400:
                raise PineconeError(
                    f"pinecone {list_resp.status_code}: {list_resp.text}"
                )
            try:
                list_data = list_resp.json()
            except ValueError as exc:
                raise PineconeError(f"malformed pinecone response: {exc}") from exc

            ids = [v["id"] for v in list_data.get("vectors", []) if "id" in v]
            if ids:
                try:
                    fetch_resp = self._http().get(
                        f"{host}/vectors/fetch",
                        params=[("ids", i) for i in ids],
                        headers=self._headers(),
                    )
                except httpx.HTTPError as exc:
                    raise PineconeError(f"failed to reach Pinecone: {exc}") from exc
                if fetch_resp.status_code >= 400:
                    raise PineconeError(
                        f"pinecone {fetch_resp.status_code}: {fetch_resp.text}"
                    )
                try:
                    fetch_data = fetch_resp.json()
                except ValueError as exc:
                    raise PineconeError(
                        f"malformed pinecone response: {exc}"
                    ) from exc
                for vec in (fetch_data.get("vectors") or {}).values():
                    meta = vec.get("metadata") or {}
                    chunk_id = meta.get("chunk_id") or vec.get("id")
                    if not chunk_id:
                        continue
                    chunks.append(
                        Chunk(
                            chunk_id=chunk_id,
                            text=meta.get("text", ""),
                            heading_path=list(meta.get("heading_path") or []),
                            page=meta.get("page"),
                            token_count=meta.get("token_count") or 0,
                            source_path=meta.get("source_path"),
                        )
                    )

            next_token = (list_data.get("pagination") or {}).get("next") or None
            if not next_token:
                break
        return chunks

    def delete_collection(self, collection: str) -> None:
        native = self.native_collection_name(collection)
        try:
            resp = self._http().delete(
                self._control_url(f"/indexes/{native}"), headers=self._headers()
            )
        except httpx.HTTPError as exc:
            raise PineconeError(f"failed to reach Pinecone: {exc}") from exc
        # 404 means the index didn't exist — treat as success (Qdrant store
        # has the same semantics).
        if resp.status_code == 404:
            return
        if resp.status_code >= 400:
            raise PineconeError(f"pinecone {resp.status_code}: {resp.text}")
        self._host_cache.pop(native, None)


def _chunk_metadata(chunk: Chunk) -> dict[str, Any]:
    """Pinecone metadata values must be primitives or list-of-strings.

    Drop ``None`` so we don't trip the type check; the search side
    fills missing keys back in with safe defaults.
    """
    meta: dict[str, Any] = {
        "chunk_id": chunk.chunk_id,
        "text": chunk.text,
        "heading_path": list(chunk.heading_path),
        "token_count": chunk.token_count,
    }
    if chunk.page is not None:
        meta["page"] = chunk.page
    if chunk.source_path is not None:
        meta["source_path"] = chunk.source_path
    return meta
