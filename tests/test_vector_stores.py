"""Unit tests for the VectorStore axis (slice 15).

Three backends — local Qdrant (already in use), Qdrant Cloud, and
Pinecone — sit behind a uniform :class:`VectorStore` Protocol so the
sweep planner (slice 12) can treat the vector store as another
benchmark axis. Deterministic logic worth testing:

- ID parsing / validation
- :class:`VectorStoreRegistry` availability flags driven by env vars
- ``build()`` returns a concrete store for known ids and refuses cloud
  ids when the credential is missing
- Native collection-name mapping per backend (Qdrant accepts the
  logical name as-is; Pinecone needs lowercase + dashes)
- HTTP request shape for the Pinecone REST API mocked via
  ``httpx.MockTransport``

Per PRD §Testing Decisions: HTTP boundaries are mocked; we never spin
a real Qdrant Cloud or Pinecone process. The local + cloud Qdrant
backends are driven through a tiny fake client so we don't depend on
``qdrant-client`` internals.
"""

from __future__ import annotations

import httpx
import pytest

from benchrag.models.chunk import Chunk
from benchrag.retrieval.sparse import SparseVector
from benchrag.vectorstore import VectorStoreRegistry
from benchrag.vectorstore.base import (
    VectorStoreError,
    parse_vector_store_id,
)
from benchrag.vectorstore.local_qdrant import LocalQdrantStore
from benchrag.vectorstore.pinecone import PineconeStore
from benchrag.vectorstore.qdrant_cloud import QdrantCloudStore


# ---------------------------------------------------------------- id parsing


def test_parse_vector_store_id_accepts_known_providers():
    assert parse_vector_store_id("local_qdrant") == "local_qdrant"
    assert parse_vector_store_id("qdrant_cloud") == "qdrant_cloud"
    assert parse_vector_store_id("pinecone") == "pinecone"


def test_parse_vector_store_id_rejects_unknown_provider():
    with pytest.raises(ValueError):
        parse_vector_store_id("weaviate")


def test_parse_vector_store_id_rejects_empty_string():
    with pytest.raises(ValueError):
        parse_vector_store_id("")


# ---------------------------------------------------------------- LocalQdrantStore


class _FakeQdrantClient:
    """Minimal stand-in for ``QdrantClient`` covering the methods we call."""

    def __init__(self):
        self.collections: dict[str, dict] = {}
        self.points: dict[str, list] = {}
        self.dense_results: list = []
        self.sparse_results: list = []
        self.created_args: list[dict] = []
        self.upsert_calls: list[dict] = []
        self.search_calls: list[dict] = []
        self.deleted: list[str] = []
        # Records to return from ``scroll`` keyed by collection name.
        self.scroll_pages: dict[str, list[list[dict]]] = {}
        self.scroll_calls: list[dict] = []

    def scroll(
        self,
        *,
        collection_name,
        limit,
        with_payload=True,
        with_vectors=False,
        offset=None,
    ):
        self.scroll_calls.append(
            {
                "collection_name": collection_name,
                "limit": limit,
                "offset": offset,
            }
        )
        pages = self.scroll_pages.get(collection_name, [])
        idx = offset or 0
        if idx >= len(pages):
            return ([], None)

        class _Record:
            def __init__(self, payload):
                self.payload = payload

        records = [_Record(p) for p in pages[idx]]
        next_offset = idx + 1 if idx + 1 < len(pages) else None
        return (records, next_offset)

    def get_collections(self):
        class _Coll:
            def __init__(self, name):
                self.name = name

        class _Wrap:
            def __init__(self, names):
                self.collections = [_Coll(n) for n in names]

        return _Wrap(list(self.collections.keys()))

    def create_collection(self, *, collection_name, vectors_config, sparse_vectors_config):
        self.collections[collection_name] = {
            "vectors_config": vectors_config,
            "sparse_vectors_config": sparse_vectors_config,
        }
        self.created_args.append(
            {
                "collection_name": collection_name,
                "vectors_config": vectors_config,
                "sparse_vectors_config": sparse_vectors_config,
            }
        )

    def upsert(self, *, collection_name, points, wait=True):
        self.points.setdefault(collection_name, []).extend(points)
        self.upsert_calls.append(
            {"collection_name": collection_name, "points": list(points), "wait": wait}
        )

    def query_points(
        self, *, collection_name, query, using, limit, with_payload=True
    ):
        self.search_calls.append(
            {
                "collection_name": collection_name,
                "query": query,
                "using": using,
                "limit": limit,
            }
        )

        class _Hit:
            def __init__(self, score, payload):
                self.score = score
                self.payload = payload

        class _Resp:
            def __init__(self, points):
                self.points = points

        # Dense queries pass a raw ``list[float]``; sparse queries pass a
        # ``SparseVector`` with ``indices``/``values``.
        is_sparse = hasattr(query, "indices")
        results = self.sparse_results if is_sparse else self.dense_results
        points = [
            _Hit(r.get("score", 1.0), {k: v for k, v in r.items() if k != "score"})
            for r in results[:limit]
        ]
        return _Resp(points)

    def delete_collection(self, *, collection_name):
        self.deleted.append(collection_name)
        self.collections.pop(collection_name, None)


def _chunk(cid: str = "c1") -> Chunk:
    return Chunk(
        chunk_id=cid,
        text="hello",
        heading_path=["intro"],
        page=1,
        source_path="/x.pdf",
        token_count=1,
    )


def test_local_qdrant_store_id():
    store = LocalQdrantStore(url="http://localhost:6333", _client=_FakeQdrantClient())
    assert store.vector_store_id == "local_qdrant"


def test_local_qdrant_store_native_name_is_logical_name():
    store = LocalQdrantStore(url="http://localhost:6333", _client=_FakeQdrantClient())
    assert store.native_collection_name("dataset_7__abc123") == "dataset_7__abc123"


def test_local_qdrant_ensure_collection_creates_when_missing():
    fake = _FakeQdrantClient()
    store = LocalQdrantStore(url="http://localhost:6333", _client=fake)
    store.ensure_collection("dataset_7__abc", dimension=384)
    assert "dataset_7__abc" in fake.collections
    args = fake.created_args[0]
    assert args["collection_name"] == "dataset_7__abc"


def test_local_qdrant_ensure_collection_is_idempotent():
    fake = _FakeQdrantClient()
    store = LocalQdrantStore(url="http://localhost:6333", _client=fake)
    store.ensure_collection("dataset_7__abc", dimension=384)
    store.ensure_collection("dataset_7__abc", dimension=384)
    assert len(fake.created_args) == 1


def test_local_qdrant_upsert_writes_dense_and_sparse():
    fake = _FakeQdrantClient()
    store = LocalQdrantStore(url="http://localhost:6333", _client=fake)
    chunks = [_chunk("c1"), _chunk("c2")]
    dense = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    sparse = [SparseVector(indices=[1], values=[1.0]), SparseVector(indices=[2], values=[1.0])]
    store.upsert("col", chunks=chunks, dense_vectors=dense, sparse_vectors=sparse)
    assert len(fake.points["col"]) == 2


def test_local_qdrant_search_dense_returns_payload_with_score():
    fake = _FakeQdrantClient()
    fake.dense_results = [{"score": 0.9, "chunk_id": "c1", "text": "hello"}]
    store = LocalQdrantStore(url="http://localhost:6333", _client=fake)
    hits = store.search_dense("col", query_vector=[0.0, 0.0], k=5)
    assert hits[0]["score"] == 0.9
    assert hits[0]["chunk_id"] == "c1"


def test_local_qdrant_search_sparse_returns_payload_with_score():
    fake = _FakeQdrantClient()
    fake.sparse_results = [{"score": 0.7, "chunk_id": "c2", "text": "world"}]
    store = LocalQdrantStore(url="http://localhost:6333", _client=fake)
    hits = store.search_sparse(
        "col", sparse_vector=SparseVector(indices=[1], values=[1.0]), k=5
    )
    assert hits[0]["score"] == 0.7
    assert hits[0]["chunk_id"] == "c2"


def test_local_qdrant_list_chunks_reconstructs_from_payload():
    fake = _FakeQdrantClient()
    fake.scroll_pages["col"] = [
        [
            {
                "chunk_id": "c1",
                "text": "alpha",
                "heading_path": ["intro"],
                "page": 1,
                "source_path": "/x.pdf",
                "token_count": 5,
                "doc_id": "d1",
                "bbox": [0.0, 0.0, 1.0, 1.0],
            },
        ],
        [
            {
                "chunk_id": "c2",
                "text": "beta",
                "heading_path": [],
                "page": 2,
                "source_path": "/x.pdf",
                "token_count": 4,
                "doc_id": "d1",
                "bbox": None,
            },
        ],
    ]
    store = LocalQdrantStore(url="http://localhost:6333", _client=fake)
    chunks = store.list_chunks("col")
    assert [c.chunk_id for c in chunks] == ["c1", "c2"]
    assert chunks[0].text == "alpha"
    assert chunks[0].heading_path == ["intro"]
    assert chunks[0].page == 1
    assert chunks[0].source_path == "/x.pdf"
    assert chunks[0].token_count == 5
    assert chunks[0].doc_id == "d1"
    assert chunks[0].bbox == [0.0, 0.0, 1.0, 1.0]
    # Pagination: both pages drained until next_offset is None.
    assert len(fake.scroll_calls) >= 2


def test_local_qdrant_list_chunks_empty_collection_returns_empty():
    fake = _FakeQdrantClient()
    store = LocalQdrantStore(url="http://localhost:6333", _client=fake)
    assert store.list_chunks("missing") == []


def test_local_qdrant_delete_collection_removes_when_present():
    fake = _FakeQdrantClient()
    fake.collections["col"] = {}
    store = LocalQdrantStore(url="http://localhost:6333", _client=fake)
    store.delete_collection("col")
    assert fake.deleted == ["col"]


def test_local_qdrant_delete_collection_noop_when_missing():
    fake = _FakeQdrantClient()
    store = LocalQdrantStore(url="http://localhost:6333", _client=fake)
    store.delete_collection("col")
    assert fake.deleted == []


def test_local_qdrant_collection_exists_true_when_present():
    fake = _FakeQdrantClient()
    fake.collections["col"] = {}
    store = LocalQdrantStore(url="http://localhost:6333", _client=fake)
    assert store.collection_exists("col") is True


def test_local_qdrant_collection_exists_false_when_missing():
    fake = _FakeQdrantClient()
    store = LocalQdrantStore(url="http://localhost:6333", _client=fake)
    assert store.collection_exists("col") is False


# ---------------------------------------------------------------- QdrantCloudStore


def test_qdrant_cloud_store_id():
    store = QdrantCloudStore(
        url="https://x.cloud.qdrant.io", api_key="k", _client=_FakeQdrantClient()
    )
    assert store.vector_store_id == "qdrant_cloud"


def test_qdrant_cloud_store_native_name_is_logical_name():
    store = QdrantCloudStore(
        url="https://x.cloud.qdrant.io", api_key="k", _client=_FakeQdrantClient()
    )
    assert store.native_collection_name("dataset_42__deadbeef") == "dataset_42__deadbeef"


def test_qdrant_cloud_store_round_trips_dense_search():
    fake = _FakeQdrantClient()
    fake.dense_results = [{"score": 0.85, "chunk_id": "c1"}]
    store = QdrantCloudStore(url="https://x.cloud.qdrant.io", api_key="k", _client=fake)
    store.ensure_collection("col", dimension=384)
    store.upsert(
        "col",
        chunks=[_chunk()],
        dense_vectors=[[0.1, 0.2, 0.3]],
        sparse_vectors=None,
    )
    hits = store.search_dense("col", query_vector=[0.0, 0.0], k=1)
    assert hits[0]["chunk_id"] == "c1"


# ---------------------------------------------------------------- PineconeStore


def test_pinecone_store_id():
    store = PineconeStore(api_key="k", environment="us-east-1-aws")
    assert store.vector_store_id == "pinecone"


def test_pinecone_native_name_lowercases_and_uses_dashes():
    """Pinecone serverless indexes only allow lowercase + dashes."""
    store = PineconeStore(api_key="k", environment="us-east-1-aws")
    assert store.native_collection_name("dataset_7__ABC123") == "dataset-7--abc123"


def test_pinecone_native_name_idempotent_when_already_normalized():
    store = PineconeStore(api_key="k", environment="us-east-1-aws")
    assert store.native_collection_name("dataset-7--abc") == "dataset-7--abc"


def _pinecone_create_response(name: str):
    return {
        "name": name,
        "dimension": 384,
        "host": f"{name}-fake.svc.us-east-1-aws.pinecone.io",
        "metric": "cosine",
        "status": {"ready": True, "state": "Ready"},
    }


def test_pinecone_ensure_collection_creates_index_when_missing():
    captured: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET" and req.url.path == "/indexes/dataset-7--abc":
            return httpx.Response(404, json={"error": "not found"})
        if req.method == "POST" and req.url.path == "/indexes":
            captured.append(
                {"path": req.url.path, "method": req.method, "body": req.content}
            )
            return httpx.Response(201, json=_pinecone_create_response("dataset-7--abc"))
        return httpx.Response(404)

    client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="https://api.pinecone.io",
    )
    store = PineconeStore(api_key="k", environment="us-east-1-aws", client=client)
    store.ensure_collection("dataset_7__abc", dimension=384)
    assert len(captured) == 1


def test_pinecone_ensure_collection_skips_create_when_present():
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(f"{req.method} {req.url.path}")
        if req.method == "GET" and req.url.path == "/indexes/dataset-7--abc":
            return httpx.Response(200, json=_pinecone_create_response("dataset-7--abc"))
        return httpx.Response(500)

    client = httpx.Client(
        transport=httpx.MockTransport(handler),
        base_url="https://api.pinecone.io",
    )
    store = PineconeStore(api_key="k", environment="us-east-1-aws", client=client)
    store.ensure_collection("dataset_7__abc", dimension=384)
    # Only the GET happened — no POST.
    assert seen == ["GET /indexes/dataset-7--abc"]


def test_pinecone_upsert_posts_to_index_host_with_dense_and_sparse():
    captured: list[dict] = []
    host_url = "https://dataset-7--abc-fake.svc.us-east-1-aws.pinecone.io"

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET" and req.url.path == "/indexes/dataset-7--abc":
            return httpx.Response(200, json=_pinecone_create_response("dataset-7--abc"))
        if req.method == "POST" and req.url.path == "/vectors/upsert":
            import json

            captured.append({"url": str(req.url), "body": json.loads(req.content)})
            return httpx.Response(200, json={"upserted_count": 1})
        return httpx.Response(500)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    store = PineconeStore(api_key="k", environment="us-east-1-aws", client=client)
    chunks = [_chunk("c1")]
    store.upsert(
        "dataset_7__abc",
        chunks=chunks,
        dense_vectors=[[0.1, 0.2, 0.3]],
        sparse_vectors=[SparseVector(indices=[1, 2], values=[1.0, 0.5])],
    )
    assert len(captured) == 1
    body = captured[0]["body"]
    assert body["vectors"][0]["id"] == "c1"
    assert body["vectors"][0]["values"] == [0.1, 0.2, 0.3]
    assert body["vectors"][0]["sparse_values"] == {
        "indices": [1, 2],
        "values": [1.0, 0.5],
    }
    assert host_url in captured[0]["url"]


def test_pinecone_search_dense_returns_payload_with_score():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET" and req.url.path == "/indexes/dataset-7--abc":
            return httpx.Response(200, json=_pinecone_create_response("dataset-7--abc"))
        if req.method == "POST" and req.url.path == "/query":
            return httpx.Response(
                200,
                json={
                    "matches": [
                        {
                            "id": "c1",
                            "score": 0.91,
                            "metadata": {
                                "chunk_id": "c1",
                                "text": "hello",
                                "heading_path": ["Intro"],
                                "page": 1,
                                "source_path": "/x.pdf",
                                "token_count": 1,
                            },
                        }
                    ],
                },
            )
        return httpx.Response(500)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    store = PineconeStore(api_key="k", environment="us-east-1-aws", client=client)
    hits = store.search_dense("dataset_7__abc", query_vector=[0.1, 0.2], k=3)
    assert hits[0]["score"] == 0.91
    assert hits[0]["chunk_id"] == "c1"
    assert hits[0]["text"] == "hello"


def test_pinecone_search_sparse_returns_payload_with_score():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET" and req.url.path == "/indexes/dataset-7--abc":
            return httpx.Response(200, json=_pinecone_create_response("dataset-7--abc"))
        if req.method == "POST" and req.url.path == "/query":
            import json

            body = json.loads(req.content)
            assert "sparse_vector" in body
            assert body["sparse_vector"] == {"indices": [1], "values": [1.0]}
            return httpx.Response(
                200,
                json={
                    "matches": [
                        {
                            "id": "c2",
                            "score": 0.6,
                            "metadata": {
                                "chunk_id": "c2",
                                "text": "world",
                                "heading_path": [],
                                "page": None,
                                "source_path": "/x.pdf",
                                "token_count": 1,
                            },
                        }
                    ],
                },
            )
        return httpx.Response(500)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    store = PineconeStore(api_key="k", environment="us-east-1-aws", client=client)
    hits = store.search_sparse(
        "dataset_7__abc",
        sparse_vector=SparseVector(indices=[1], values=[1.0]),
        k=2,
    )
    assert hits[0]["chunk_id"] == "c2"


def test_pinecone_list_chunks_paginates_through_list_then_fetches():
    """list returns ids in pages; fetch returns metadata; chunks rebuilt."""

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET" and req.url.path == "/indexes/dataset-7--abc":
            return httpx.Response(200, json=_pinecone_create_response("dataset-7--abc"))
        if req.method == "GET" and req.url.path == "/vectors/list":
            token = req.url.params.get("paginationToken")
            if not token:
                return httpx.Response(
                    200,
                    json={
                        "vectors": [{"id": "c1"}, {"id": "c2"}],
                        "pagination": {"next": "page2"},
                    },
                )
            return httpx.Response(
                200,
                json={"vectors": [{"id": "c3"}], "pagination": {}},
            )
        if req.method == "GET" and req.url.path == "/vectors/fetch":
            ids = req.url.params.get_list("ids")
            vectors = {}
            for cid in ids:
                vectors[cid] = {
                    "id": cid,
                    "metadata": {
                        "chunk_id": cid,
                        "text": f"text-{cid}",
                        "heading_path": [],
                        "token_count": 1,
                        "source_path": "/x.pdf",
                    },
                }
            return httpx.Response(200, json={"vectors": vectors})
        return httpx.Response(500)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    store = PineconeStore(api_key="k", environment="us-east-1-aws", client=client)
    chunks = store.list_chunks("dataset_7__abc")
    ids = sorted(c.chunk_id for c in chunks)
    assert ids == ["c1", "c2", "c3"]


def test_pinecone_delete_collection_calls_api():
    deleted: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "DELETE" and req.url.path == "/indexes/dataset-7--abc":
            deleted.append(req.url.path)
            return httpx.Response(202)
        return httpx.Response(500)

    client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://api.pinecone.io"
    )
    store = PineconeStore(api_key="k", environment="us-east-1-aws", client=client)
    store.delete_collection("dataset_7__abc")
    assert deleted == ["/indexes/dataset-7--abc"]


def test_pinecone_collection_exists_true_when_describe_200():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET" and req.url.path == "/indexes/dataset-7--abc":
            return httpx.Response(200, json=_pinecone_create_response("dataset-7--abc"))
        return httpx.Response(500)

    client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://api.pinecone.io"
    )
    store = PineconeStore(api_key="k", environment="us-east-1-aws", client=client)
    assert store.collection_exists("dataset_7__abc") is True


def test_pinecone_collection_exists_false_when_describe_404():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET" and req.url.path == "/indexes/dataset-7--abc":
            return httpx.Response(404, json={"error": "not found"})
        return httpx.Response(500)

    client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://api.pinecone.io"
    )
    store = PineconeStore(api_key="k", environment="us-east-1-aws", client=client)
    assert store.collection_exists("dataset_7__abc") is False


def test_pinecone_delete_collection_404_is_noop():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "DELETE":
            return httpx.Response(404)
        return httpx.Response(500)

    client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://api.pinecone.io"
    )
    store = PineconeStore(api_key="k", environment="us-east-1-aws", client=client)
    # Should not raise.
    store.delete_collection("dataset_7__abc")


# ---------------------------------------------------------------- registry


def test_registry_lists_local_qdrant_as_always_available():
    reg = VectorStoreRegistry(env={})
    rows = {e.id: e for e in reg.available()}
    assert "local_qdrant" in rows
    assert rows["local_qdrant"].available is True


def test_registry_lists_cloud_stores_as_unavailable_without_keys():
    reg = VectorStoreRegistry(env={})
    rows = {e.id: e for e in reg.available()}
    assert rows["qdrant_cloud"].available is False
    assert "QDRANT_CLOUD_API_KEY" in rows["qdrant_cloud"].reason
    assert rows["pinecone"].available is False
    assert "PINECONE_API_KEY" in rows["pinecone"].reason


def test_registry_marks_qdrant_cloud_available_with_url_and_key():
    reg = VectorStoreRegistry(
        env={
            "QDRANT_CLOUD_URL": "https://x.qdrant.io",
            "QDRANT_CLOUD_API_KEY": "key",
        }
    )
    rows = {e.id: e for e in reg.available()}
    assert rows["qdrant_cloud"].available is True


def test_registry_marks_qdrant_cloud_unavailable_without_url():
    reg = VectorStoreRegistry(env={"QDRANT_CLOUD_API_KEY": "key"})
    rows = {e.id: e for e in reg.available()}
    assert rows["qdrant_cloud"].available is False
    assert "QDRANT_CLOUD_URL" in rows["qdrant_cloud"].reason


def test_registry_marks_pinecone_available_with_key_and_env():
    reg = VectorStoreRegistry(
        env={"PINECONE_API_KEY": "key", "PINECONE_ENVIRONMENT": "us-east-1-aws"}
    )
    rows = {e.id: e for e in reg.available()}
    assert rows["pinecone"].available is True


def test_registry_marks_pinecone_unavailable_without_environment():
    reg = VectorStoreRegistry(env={"PINECONE_API_KEY": "key"})
    rows = {e.id: e for e in reg.available()}
    assert rows["pinecone"].available is False
    assert "PINECONE_ENVIRONMENT" in rows["pinecone"].reason


def test_registry_build_local_qdrant_returns_local_store():
    reg = VectorStoreRegistry(env={})
    store = reg.build("local_qdrant")
    assert isinstance(store, LocalQdrantStore)


def test_registry_build_qdrant_cloud_returns_cloud_store():
    reg = VectorStoreRegistry(
        env={
            "QDRANT_CLOUD_URL": "https://x.qdrant.io",
            "QDRANT_CLOUD_API_KEY": "key",
        }
    )
    store = reg.build("qdrant_cloud")
    assert isinstance(store, QdrantCloudStore)


def test_registry_build_pinecone_returns_pinecone_store():
    reg = VectorStoreRegistry(
        env={"PINECONE_API_KEY": "key", "PINECONE_ENVIRONMENT": "us-east-1-aws"}
    )
    store = reg.build("pinecone")
    assert isinstance(store, PineconeStore)


def test_registry_build_refuses_cloud_without_credentials():
    reg = VectorStoreRegistry(env={})
    with pytest.raises(VectorStoreError):
        reg.build("qdrant_cloud")
    with pytest.raises(VectorStoreError):
        reg.build("pinecone")


def test_registry_build_refuses_unknown_provider():
    reg = VectorStoreRegistry(env={})
    with pytest.raises(VectorStoreError):
        reg.build("weaviate")
