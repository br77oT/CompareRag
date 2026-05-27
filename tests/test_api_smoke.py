"""Smoke tests for the dataset-scoped API.

Slice 02 introduces ``Dataset`` as the unit of corpus organization. Ingest +
query are scoped under ``/datasets/:id/...``. We stub the external boundaries
(PDF parser, embedder, Qdrant, Ollama); per PRD §Testing Decisions, thin
routes get smoke tests at most.
"""

from __future__ import annotations

import sqlite3

import pytest
from fastapi.testclient import TestClient

from benchrag.api import datasets as datasets_api
from benchrag.api import embedders as embedders_api
from benchrag.api import generators as generators_api
from benchrag.api import ingest_query
from benchrag.api import pdf_regions as pdf_regions_api
from benchrag.api import traces as traces_api
from benchrag.generation import ollama as ollama_gen
from benchrag.ingestion import document_processor
from benchrag.ingestion.runs import collection_name_for_config
from benchrag.chunking import Section
from benchrag.main import create_app
from benchrag.store import db as db_module


def _default_collection_for(dataset_id: int) -> str:
    """The collection name the default ingest (no parser/chunker/embedder set) lands in."""
    return collection_name_for_config(
        dataset_id=dataset_id,
        parser=ingest_query.DEFAULT_PARSER,
        chunker_id=ingest_query._default_chunker_id(),
        embedder_id=ingest_query._default_embedder_id(),
    )


class FakeEmbedder:
    dimension = 4
    embedder_id = "bge:BAAI/bge-small-en-v1.5"

    def embed(self, texts):
        # Deterministic, non-normalized — just enough shape for routing.
        return [[float(len(t)), 0.0, 0.0, 0.0] for t in texts]

    def embed_with_usage(self, texts):
        # Slice 08: usage propagation. ``prompt_tokens=0`` matches the
        # default ``bge`` (local) embedder behaviour.
        from benchrag.embedding.base import EmbedResult

        return EmbedResult(vectors=self.embed(texts), prompt_tokens=0)


@pytest.fixture
def db(monkeypatch) -> sqlite3.Connection:
    """Wire every ``connect()`` call to a single in-memory SQLite."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    db_module.migrate(conn)
    monkeypatch.setattr(db_module, "connect", lambda: conn)
    monkeypatch.setattr(datasets_api, "connect", lambda: conn)
    monkeypatch.setattr(ingest_query, "connect", lambda: conn)
    monkeypatch.setattr(traces_api, "connect", lambda: conn)
    monkeypatch.setattr(pdf_regions_api, "connect", lambda: conn)
    yield conn
    conn.close()


class FakeVectorStore:
    """In-memory stand-in for a :class:`VectorStore` impl.

    Slice 15 routed ingest + query through the VectorStore Protocol;
    smoke tests inject this fake so the FastAPI handlers exercise the
    same code path that production hits, minus any real network IO.
    The ``vector_store_id`` matches whichever id the request asked for
    so ``IngestionRun.vector_store_id`` round-trips correctly.
    """

    def __init__(self, *, retrieved_hits, sparse_hits=None, vector_store_id="local_qdrant"):
        self.vector_store_id = vector_store_id
        self._retrieved = retrieved_hits
        self._sparse = sparse_hits if sparse_hits is not None else retrieved_hits
        self.upserted: dict[str, dict] = {}
        self.deleted: list[str] = []

    def native_collection_name(self, name: str) -> str:
        return name

    def collection_exists(self, name: str) -> bool:
        return name in self.upserted

    def ensure_collection(self, name, dim):
        self.upserted.setdefault(name, {"dim": dim, "chunks": [], "sparse": []})

    def upsert(self, name, chunks, dense_vectors, sparse_vectors=None):
        self.upserted.setdefault(name, {"dim": 0, "chunks": [], "sparse": []})
        self.upserted[name]["chunks"].extend(chunks)
        if sparse_vectors is not None:
            self.upserted[name]["sparse"].extend(sparse_vectors)

    def search_dense(self, name, query_vector, k):
        return self._retrieved[:k]

    def search_sparse(self, name, sparse_vector, k):
        return self._sparse[:k]

    def delete_collection(self, name):
        self.deleted.append(name)


def _install_pipeline_fakes(monkeypatch, retrieved_hits, sparse_hits=None):
    # Slice 06: the embedder is now built through a registry keyed by id.
    # Replace the cache lookup so any id resolves to the deterministic fake.
    ingest_query._embedder_for_id.cache_clear()
    ingest_query._chunker_for_id.cache_clear()
    ingest_query._vector_store_for_id.cache_clear()
    monkeypatch.setattr(ingest_query, "_embedder_for_id", lambda _id: FakeEmbedder())
    monkeypatch.setattr(document_processor, "parse_pdf", lambda path: _fake_sections())
    monkeypatch.setattr(ingest_query, "parse_pdf", lambda path: _fake_sections())

    # Slice 15: a single FakeVectorStore handles both ingest + query for
    # whichever vector_store id the request specifies. ``upserted`` is
    # exposed back to the caller so assertions on the round-trip can
    # peek at the in-memory state — same shape as the pre-slice-15
    # dict-of-dicts fake.
    fake_stores: dict[str, FakeVectorStore] = {}

    def _fake_store_for(vsid: str) -> FakeVectorStore:
        if vsid not in fake_stores:
            fake_stores[vsid] = FakeVectorStore(
                retrieved_hits=retrieved_hits,
                sparse_hits=sparse_hits,
                vector_store_id=vsid,
            )
        return fake_stores[vsid]

    monkeypatch.setattr(ingest_query, "_vector_store_for_id", _fake_store_for)

    monkeypatch.setattr(
        ollama_gen,
        "chat",
        lambda messages, **kw: {"answer": "stub answer", "usage": {}, "model": "stub"},
    )
    monkeypatch.setattr(
        ingest_query,
        "chat",
        lambda messages, **kw: {"answer": "stub answer", "usage": {}, "model": "stub"},
    )
    # Expose a "first store" view that matches the legacy shape — most
    # tests only ingest into one store, so this stays interchangeable
    # with the pre-slice-15 ``upserted`` dict.
    return _LazyStoresView(fake_stores)


class _LazyStoresView:
    """``upserted = _install_pipeline_fakes(...)`` used to be a dict;
    keep the same shape by proxying to whichever store the test wrote
    to. Tests that need to inspect a specific store look it up by id.
    """

    def __init__(self, stores: dict[str, FakeVectorStore]):
        self._stores = stores

    def _primary(self) -> dict | None:
        if not self._stores:
            return None
        return next(iter(self._stores.values())).upserted

    def __contains__(self, key):
        primary = self._primary()
        return primary is not None and key in primary

    def __getitem__(self, key):
        primary = self._primary()
        if primary is None:
            raise KeyError(key)
        return primary[key]

    def keys(self):
        primary = self._primary()
        return primary.keys() if primary is not None else []

    def values(self):
        primary = self._primary()
        return primary.values() if primary is not None else []

    def items(self):
        primary = self._primary()
        return primary.items() if primary is not None else []

    def for_store(self, vector_store_id: str) -> FakeVectorStore:
        return self._stores[vector_store_id]


def _fake_sections():
    return [Section(heading_path=["Intro"], text="hello world", page=1)]


def test_healthz():
    client = TestClient(create_app())
    assert client.get("/healthz").json() == {"ok": True}


def test_create_list_get_delete_dataset(db, tmp_path):
    client = TestClient(create_app())

    # Empty list.
    r = client.get("/datasets")
    assert r.status_code == 200
    assert r.json() == []

    # Create.
    r = client.post("/datasets", json={"name": "alpha", "corpus_path": str(tmp_path)})
    assert r.status_code == 201, r.text
    created = r.json()
    assert created["name"] == "alpha"
    assert created["corpus_path"] == str(tmp_path)
    ds_id = created["id"]

    # Get by id.
    r = client.get(f"/datasets/{ds_id}")
    assert r.status_code == 200
    assert r.json()["id"] == ds_id

    # List.
    r = client.get("/datasets")
    assert r.status_code == 200
    assert [d["id"] for d in r.json()] == [ds_id]

    # Delete.
    r = client.delete(f"/datasets/{ds_id}")
    assert r.status_code == 204

    # Gone.
    r = client.get(f"/datasets/{ds_id}")
    assert r.status_code == 404


def test_create_dataset_rejects_duplicate_name(db, tmp_path):
    client = TestClient(create_app())
    body = {"name": "dup", "corpus_path": str(tmp_path)}
    assert client.post("/datasets", json=body).status_code == 201
    r = client.post("/datasets", json=body)
    assert r.status_code == 409, r.text


def test_ingest_then_query_round_trip_under_dataset(db, monkeypatch, tmp_path):
    pdf = tmp_path / "fake.pdf"
    pdf.write_text("not really a pdf, parse_pdf is stubbed")

    hits = [
        {"chunk_id": "c_1", "text": "hello world", "score": 0.9, "heading_path": ["Intro"], "page": 1}
    ]
    upserted = _install_pipeline_fakes(monkeypatch, hits)

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds1", "corpus_path": str(tmp_path)})
    assert r.status_code == 201, r.text
    ds_id = r.json()["id"]

    r = client.post(f"/datasets/{ds_id}/ingest", json={"path": str(pdf)})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["chunks_ingested"] >= 1
    expected_collection = _default_collection_for(ds_id)
    assert body["collection"] == expected_collection
    # Slice 07: ingestion lands in a content-addressed collection per
    # (parser, chunker, embedder) tuple.
    assert expected_collection in upserted
    # Slice 04: ingestion writes sparse vectors alongside dense ones.
    assert len(upserted[expected_collection]["sparse"]) == body["chunks_ingested"]
    assert body["cached"] is False
    assert body["parser"] == ingest_query.DEFAULT_PARSER

    r = client.post(f"/datasets/{ds_id}/query", json={"question": "what?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == "stub answer"
    assert body["retrieved"][0]["chunk_id"] == "c_1"
    # Slice 03: every query writes a Trace row and surfaces its id.
    assert isinstance(body["trace_id"], int) and body["trace_id"] > 0
    # Slice 04: default retriever surfaces in the response and Trace.
    assert body["retriever"] == "dense"


def test_query_writes_trace_with_per_substage_timings(db, monkeypatch, tmp_path):
    """Slice 04: retriever sub-stages (embed_query, dense_search, ...) land on the Trace."""
    hits = [{"chunk_id": "c_1", "text": "hello world", "score": 0.9, "heading_path": [], "page": 1}]
    _install_pipeline_fakes(monkeypatch, hits)

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]

    r = client.post(f"/datasets/{ds_id}/query", json={"question": "what?"})
    trace_id = r.json()["trace_id"]

    r = client.get(f"/traces/{trace_id}")
    assert r.status_code == 200, r.text
    trace = r.json()
    assert trace["id"] == trace_id
    assert trace["dataset_id"] == ds_id
    stage_names = [s["stage_name"] for s in trace["stages"]]
    # Dense retriever produces these two sub-stages; then generate.
    assert stage_names == ["embed_query", "dense_search", "generate"]
    for s in trace["stages"]:
        assert s["duration_ms"] >= 0
        assert "started_at" in s
    assert trace["retrieval_results"][0]["chunk_id"] == "c_1"
    assert "Question: what?" in trace["prompt"]
    assert trace["answer"] == "stub answer"
    # Slice 04: Trace records the retriever variant used.
    assert trace["retriever"] == "dense"
    # Slice 05: Trace records the generator variant used; default is the
    # local Ollama model from settings.
    assert trace["generator"].startswith("ollama:")
    # Slice 08: a local-only pipeline (bge + ollama) costs $0. The
    # ``prices_as_of`` field is still populated so the UI can render
    # the disclaimer for any Trace, not just cloud ones.
    assert trace["cost_usd"] == 0.0
    assert "prices_as_of" in trace


def test_query_with_bm25_retriever_uses_sparse_search_and_records_provenance(
    db, monkeypatch, tmp_path
):
    sparse_hits = [
        {"chunk_id": "c_bm25", "text": "lexical hit", "score": 3.4, "heading_path": [], "page": 2}
    ]
    _install_pipeline_fakes(monkeypatch, retrieved_hits=[], sparse_hits=sparse_hits)

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]

    r = client.post(
        f"/datasets/{ds_id}/query",
        json={"question": "lexical?", "retriever": "bm25"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["retriever"] == "bm25"
    assert body["retrieved"][0]["chunk_id"] == "c_bm25"

    trace = client.get(f"/traces/{body['trace_id']}").json()
    stage_names = [s["stage_name"] for s in trace["stages"]]
    assert "encode_sparse" in stage_names
    assert "sparse_search" in stage_names
    assert trace["retriever"] == "bm25"


def test_query_with_hybrid_retriever_blends_dense_and_sparse(db, monkeypatch, tmp_path):
    dense_hits = [
        {"chunk_id": "c_d", "text": "d", "score": 0.9, "heading_path": [], "page": 1},
        {"chunk_id": "c_both", "text": "both", "score": 0.8, "heading_path": [], "page": 1},
    ]
    sparse_hits = [
        {"chunk_id": "c_both", "text": "both", "score": 4.0, "heading_path": [], "page": 1},
        {"chunk_id": "c_s", "text": "s", "score": 3.0, "heading_path": [], "page": 1},
    ]
    _install_pipeline_fakes(monkeypatch, retrieved_hits=dense_hits, sparse_hits=sparse_hits)

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]

    r = client.post(
        f"/datasets/{ds_id}/query",
        json={"question": "fuse?", "retriever": "hybrid"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["retriever"] == "hybrid"
    retrieved_ids = {h["chunk_id"] for h in body["retrieved"]}
    # c_both appears in both rankings, so RRF places it first.
    assert body["retrieved"][0]["chunk_id"] == "c_both"
    assert retrieved_ids == {"c_d", "c_both", "c_s"}

    trace = client.get(f"/traces/{body['trace_id']}").json()
    stage_names = [s["stage_name"] for s in trace["stages"]]
    assert "fuse" in stage_names
    assert trace["retriever"] == "hybrid"


def test_get_trace_returns_404_for_unknown_id(db):
    client = TestClient(create_app())
    r = client.get("/traces/9999")
    assert r.status_code == 404


def test_ingest_unknown_dataset_returns_404(db):
    client = TestClient(create_app())
    r = client.post("/datasets/9999/ingest", json={"path": "/anything"})
    assert r.status_code == 404


def test_query_unknown_dataset_returns_404(db):
    client = TestClient(create_app())
    r = client.post("/datasets/9999/query", json={"question": "anything?"})
    assert r.status_code == 404


def test_ingest_missing_file_returns_404(db, monkeypatch, tmp_path):
    ingest_query._embedder_for_id.cache_clear()
    ingest_query._chunker_for_id.cache_clear()
    monkeypatch.setattr(ingest_query, "_embedder_for_id", lambda _id: FakeEmbedder())
    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]
    r = client.post(f"/datasets/{ds_id}/ingest", json={"path": "/nope/does/not/exist.pdf"})
    assert r.status_code == 404


def test_query_with_no_documents_returns_409(db, monkeypatch, tmp_path):
    _install_pipeline_fakes(monkeypatch, retrieved_hits=[])
    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]
    r = client.post(f"/datasets/{ds_id}/query", json={"question": "anything?"})
    assert r.status_code == 409


def test_list_generators_returns_three_providers(db, monkeypatch):
    """Slice 05: GET /generators returns one row per (provider, model) the UI
    can route to. We stub env + local-Ollama tags so the test is hermetic."""
    from benchrag.generation import registry as registry_module

    # Force a fresh registry that sees: openai key present, anthropic missing,
    # local Ollama with no models pulled.
    monkeypatch.setattr(registry_module, "list_ollama_models", lambda **_: [])
    monkeypatch.setattr(
        generators_api,
        "ProviderRegistry",
        lambda: registry_module.ProviderRegistry(
            env={"OPENAI_API_KEY": "sk-xxx", "ANTHROPIC_API_KEY": ""},
            ollama_tags=lambda: [],
        ),
    )

    client = TestClient(create_app())
    r = client.get("/generators")
    assert r.status_code == 200, r.text
    rows = {row["id"]: row for row in r.json()}
    # Catalogue covers at least one model per provider.
    ollama_rows = [g for g in rows if g.startswith("ollama:")]
    assert ollama_rows, "expected an ollama:<model> row"
    # Local Ollama has no models pulled -> ollama entry unavailable with a
    # remediation hint.
    assert rows[ollama_rows[0]]["available"] is False
    assert "ollama pull" in rows[ollama_rows[0]]["reason"]

    assert rows["openai:gpt-4o-mini"]["available"] is True
    assert rows["anthropic:claude-haiku-4-5"]["available"] is False
    assert "ANTHROPIC_API_KEY" in rows["anthropic:claude-haiku-4-5"]["reason"]


def test_query_with_cloud_generator_routes_through_provider_registry(db, monkeypatch, tmp_path):
    """Slice 05: a ``generator: openai:...`` query body builds an OpenAI
    generator and the resulting Trace records the cloud generator id."""
    from benchrag.generation import GeneratedResponse

    hits = [{"chunk_id": "c_1", "text": "hello", "score": 0.9, "heading_path": [], "page": 1}]
    _install_pipeline_fakes(monkeypatch, hits)

    # Inject a fake Generator whose chat() returns a deterministic response.
    class FakeOpenAIGenerator:
        generator_id = "openai:gpt-4o-mini"

        def chat(self, messages, **_kw):
            return GeneratedResponse(
                answer="cloud answer",
                model="gpt-4o-mini",
                generator_id=self.generator_id,
                prompt_tokens=12,
                completion_tokens=3,
            )

    class FakeRegistry:
        def build(self, generator_id):
            assert generator_id == "openai:gpt-4o-mini"
            return FakeOpenAIGenerator()

    ingest_query._provider_registry.cache_clear()
    monkeypatch.setattr(ingest_query, "_provider_registry", lambda: FakeRegistry())
    # The test fakes also patch ingest_query.chat to a stub answer; only the
    # default-generator path hits it, so the cloud path should not call it.

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]

    r = client.post(
        f"/datasets/{ds_id}/query",
        json={"question": "q?", "generator": "openai:gpt-4o-mini"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == "cloud answer"
    assert body["generator"] == "openai:gpt-4o-mini"

    trace = client.get(f"/traces/{body['trace_id']}").json()
    assert trace["generator"] == "openai:gpt-4o-mini"
    assert trace["prompt_tokens"] == 12
    assert trace["completion_tokens"] == 3
    # Slice 08: cloud generator -> cost > 0 with the "prices as of" date
    # from the checked-in table. The bge embedder contributes $0 here.
    assert trace["cost_usd"] > 0
    assert trace["prices_as_of"]


def test_query_with_unknown_generator_returns_400(db, monkeypatch, tmp_path):
    _install_pipeline_fakes(monkeypatch, retrieved_hits=[
        {"chunk_id": "c_1", "text": "h", "score": 0.9, "heading_path": [], "page": 1}
    ])
    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]
    r = client.post(
        f"/datasets/{ds_id}/query",
        json={"question": "q?", "generator": "gemini:nano"},
    )
    # parse_generator_id rejects unknown providers; surfaces as a 400.
    assert r.status_code == 400, r.text


def test_list_embedders_returns_bge_openai_cohere(db, monkeypatch):
    """Slice 06: GET /embedders returns rows per (provider, model). We stub
    env so the cloud rows reflect a partial setup (OpenAI yes, Cohere no)."""
    from benchrag.embedding import registry as emb_registry_module

    monkeypatch.setattr(
        embedders_api,
        "EmbedderRegistry",
        lambda: emb_registry_module.EmbedderRegistry(
            env={"OPENAI_API_KEY": "sk-x", "COHERE_API_KEY": ""}
        ),
    )

    client = TestClient(create_app())
    r = client.get("/embedders")
    assert r.status_code == 200, r.text
    rows = {row["id"]: row for row in r.json()}

    # BGE small + large are always available.
    assert rows["bge:BAAI/bge-small-en-v1.5"]["available"] is True
    assert rows["bge:BAAI/bge-small-en-v1.5"]["dimension"] == 384
    assert rows["bge:BAAI/bge-large-en-v1.5"]["available"] is True

    # Cloud rows reflect the env setup.
    assert rows["openai:text-embedding-3-small"]["available"] is True
    assert rows["openai:text-embedding-3-small"]["dimension"] == 1536
    assert rows["cohere:embed-english-v3.0"]["available"] is False
    assert "COHERE_API_KEY" in rows["cohere:embed-english-v3.0"]["reason"]


def test_ingest_with_embedder_param_returns_resolved_id(
    db, monkeypatch, tmp_path
):
    """Slice 07: ingest body's ``embedder`` resolves into the response.

    The dataset row no longer pins to one embedder — that pin was a
    slice-06 stopgap. Slice 07's content-addressed IngestionRuns let
    the same dataset host multiple ``(parser, chunker, embedder)``
    tuples side-by-side.
    """
    pdf = tmp_path / "fake.pdf"
    pdf.write_text("stub")
    _install_pipeline_fakes(monkeypatch, retrieved_hits=[])

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]

    r = client.post(
        f"/datasets/{ds_id}/ingest",
        json={"path": str(pdf), "embedder": "openai:text-embedding-3-small"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["embedder"] == "openai:text-embedding-3-small"


def test_second_ingest_same_tuple_is_cached(db, monkeypatch, tmp_path):
    """Slice 07: re-ingesting the same (parser, chunker, embedder) tuple
    reuses the existing collection without re-running the pipeline."""
    pdf = tmp_path / "fake.pdf"
    pdf.write_text("stub")
    upserted = _install_pipeline_fakes(monkeypatch, retrieved_hits=[])

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]

    body_args = {"path": str(pdf), "embedder": "bge:BAAI/bge-small-en-v1.5"}
    first = client.post(f"/datasets/{ds_id}/ingest", json=body_args).json()
    assert first["cached"] is False
    first_chunks = sum(len(v["chunks"]) for v in upserted.values())

    second = client.post(f"/datasets/{ds_id}/ingest", json=body_args).json()
    assert second["cached"] is True
    assert second["collection"] == first["collection"]
    # No additional upserts on the cached path.
    assert sum(len(v["chunks"]) for v in upserted.values()) == first_chunks


def test_second_ingest_reembed_when_collection_drifted(db, monkeypatch, tmp_path):
    """Issue 21: SQLite row says cached but the collection was wiped out
    from underneath — /ingest must re-embed and return ``cached: False``
    instead of handing back a 200 that the next /query will 404 against.
    """
    pdf = tmp_path / "fake.pdf"
    pdf.write_text("stub")
    upserted = _install_pipeline_fakes(monkeypatch, retrieved_hits=[])

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]

    body_args = {"path": str(pdf), "embedder": "bge:BAAI/bge-small-en-v1.5"}
    first = client.post(f"/datasets/{ds_id}/ingest", json=body_args).json()
    assert first["cached"] is False
    collection = first["collection"]

    # Simulate the vector store losing the collection between ingests
    # (container reset, manual delete, etc.) while the SQLite row stays.
    store = upserted.for_store("local_qdrant")
    del store.upserted[collection]

    second = client.post(f"/datasets/{ds_id}/ingest", json=body_args).json()
    assert second["cached"] is False
    assert second["collection"] == collection
    # The drifted collection was re-created + re-embedded.
    assert collection in store.upserted
    assert len(store.upserted[collection]["chunks"]) >= 1


def test_different_chunker_produces_different_collection(
    db, monkeypatch, tmp_path
):
    """Slice 07: changing the chunker id flips the content_hash so a
    distinct collection is created."""
    pdf = tmp_path / "fake.pdf"
    pdf.write_text("stub")
    upserted = _install_pipeline_fakes(monkeypatch, retrieved_hits=[])

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]

    a = client.post(
        f"/datasets/{ds_id}/ingest",
        json={
            "path": str(pdf),
            "embedder": "bge:BAAI/bge-small-en-v1.5",
            "chunker": 'structure:{"target_tokens":512}',
        },
    ).json()
    b = client.post(
        f"/datasets/{ds_id}/ingest",
        json={
            "path": str(pdf),
            "embedder": "bge:BAAI/bge-small-en-v1.5",
            "chunker": 'structure:{"target_tokens":256}',
        },
    ).json()

    assert a["collection"] != b["collection"]
    assert a["cached"] is False
    assert b["cached"] is False
    # Both collections were created in Qdrant.
    assert a["collection"] in upserted
    assert b["collection"] in upserted


def test_list_ingestions_returns_completed_runs(db, monkeypatch, tmp_path):
    """Slice 07: GET /datasets/:id/ingestions surfaces every run + its
    timings + chunk count for the React "Cached" badge."""
    pdf = tmp_path / "fake.pdf"
    pdf.write_text("stub")
    _install_pipeline_fakes(monkeypatch, retrieved_hits=[])

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]

    client.post(
        f"/datasets/{ds_id}/ingest",
        json={"path": str(pdf), "embedder": "bge:BAAI/bge-small-en-v1.5"},
    )

    r = client.get(f"/datasets/{ds_id}/ingestions")
    assert r.status_code == 200, r.text
    rows = r.json()
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "done"
    assert row["embedder"] == "bge:BAAI/bge-small-en-v1.5"
    assert row["chunks_ingested"] >= 1
    # Per-stage timings recorded (parse / chunk / embed).
    assert "parse" in row["timings"]
    assert "chunk" in row["timings"]
    assert "embed" in row["timings"]


def test_list_chunkers_returns_three_providers(db):
    """Slice 07: GET /chunkers feeds the React dropdown one row per variant."""
    client = TestClient(create_app())
    r = client.get("/chunkers")
    assert r.status_code == 200, r.text
    rows = r.json()
    providers = {row["id"].split(":", 1)[0] for row in rows}
    assert {"structure", "fixed", "semantic"}.issubset(providers)
    assert all(row["available"] for row in rows)


def test_ingest_with_unknown_embedder_returns_400(db, monkeypatch, tmp_path):
    """The registry rejects unknown providers via ``parse_embedder_id``.

    We bypass ``_install_pipeline_fakes`` (which swaps out the registry
    entirely) so the real id-parsing fires.
    """
    pdf = tmp_path / "fake.pdf"
    pdf.write_text("stub")
    ingest_query._embedder_for_id.cache_clear()
    ingest_query._chunker_for_id.cache_clear()
    monkeypatch.setattr(document_processor, "parse_pdf", lambda path: _fake_sections())
    monkeypatch.setattr(ingest_query, "parse_pdf", lambda path: _fake_sections())

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]

    r = client.post(
        f"/datasets/{ds_id}/ingest",
        json={"path": str(pdf), "embedder": "vertex:textembedding-gecko"},
    )
    assert r.status_code == 400, r.text


def test_delete_dataset_cleans_up_qdrant_collections(db, monkeypatch, tmp_path):
    """Slice 07: a dataset can host many IngestionRuns; deletion drops them all.

    Slice 15: each run lives in a specific vector store; the dataset
    delete asks each store to drop its collection. The datasets API
    builds the store via the registry, so we patch
    ``VectorStoreRegistry.build`` to return a single fake that records
    every delete_collection call across the runs.
    """
    pdf = tmp_path / "fake.pdf"
    pdf.write_text("stub")
    _install_pipeline_fakes(monkeypatch, retrieved_hits=[])

    deleted: list[str] = []

    class _DeleteFake:
        def delete_collection(self, name):
            deleted.append(name)

    monkeypatch.setattr(
        datasets_api, "VectorStoreRegistry", lambda: _StubReg(_DeleteFake())
    )

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]

    a = client.post(
        f"/datasets/{ds_id}/ingest",
        json={
            "path": str(pdf),
            "embedder": "bge:BAAI/bge-small-en-v1.5",
            "chunker": 'structure:{"target_tokens":512}',
        },
    ).json()
    b = client.post(
        f"/datasets/{ds_id}/ingest",
        json={
            "path": str(pdf),
            "embedder": "bge:BAAI/bge-small-en-v1.5",
            "chunker": 'structure:{"target_tokens":256}',
        },
    ).json()

    r = client.delete(f"/datasets/{ds_id}")
    assert r.status_code == 204
    assert set(deleted) == {a["collection"], b["collection"]}


class _StubReg:
    """Returns a single stub store from ``build()`` regardless of id."""

    def __init__(self, store):
        self._store = store

    def build(self, _vector_store_id):
        return self._store


# ---------------------------------------------------- slice 15: vector store axis


def test_vector_stores_endpoint_lists_local_qdrant_as_available():
    """Local Qdrant is always available; cloud stores depend on env vars.

    We don't assume the runner has cloud creds set, so we only check
    the local row's shape — the registry's own unit tests cover the
    env-driven branches in detail.
    """
    client = TestClient(create_app())
    r = client.get("/vector_stores")
    assert r.status_code == 200, r.text
    rows = {row["id"]: row for row in r.json()}
    assert rows["local_qdrant"]["available"] is True
    # Both cloud stores should at least appear in the list (disabled or not).
    assert "qdrant_cloud" in rows
    assert "pinecone" in rows


def test_ingest_records_vector_store_id_on_run(db, monkeypatch, tmp_path):
    """The IngestRequest's vector_store field round-trips onto IngestionRun."""
    pdf = tmp_path / "fake.pdf"
    pdf.write_text("stub")
    _install_pipeline_fakes(monkeypatch, retrieved_hits=[])

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]

    resp = client.post(
        f"/datasets/{ds_id}/ingest",
        json={
            "path": str(pdf),
            "embedder": "bge:BAAI/bge-small-en-v1.5",
            "vector_store": "local_qdrant",
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["vector_store"] == "local_qdrant"

    runs = client.get(f"/datasets/{ds_id}/ingestions").json()
    assert len(runs) == 1
    assert runs[0]["vector_store"] == "local_qdrant"


def test_two_vector_stores_produce_two_distinct_collections(db, monkeypatch, tmp_path):
    """Same (parser, chunker, embedder) into two stores -> two runs."""
    pdf = tmp_path / "fake.pdf"
    pdf.write_text("stub")
    _install_pipeline_fakes(monkeypatch, retrieved_hits=[])

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]

    a = client.post(
        f"/datasets/{ds_id}/ingest",
        json={
            "path": str(pdf),
            "embedder": "bge:BAAI/bge-small-en-v1.5",
            "vector_store": "local_qdrant",
        },
    ).json()
    b = client.post(
        f"/datasets/{ds_id}/ingest",
        json={
            "path": str(pdf),
            "embedder": "bge:BAAI/bge-small-en-v1.5",
            # The pipeline-fakes registry routes any id to a fake, so a
            # 'pinecone' here doesn't need real creds.
            "vector_store": "pinecone",
        },
    ).json()
    assert a["cached"] is False
    assert b["cached"] is False
    assert a["collection"] != b["collection"]
    assert a["vector_store"] == "local_qdrant"
    assert b["vector_store"] == "pinecone"


def test_ingest_with_unknown_vector_store_returns_400(db, monkeypatch, tmp_path):
    """parse_vector_store_id refuses unknown providers; the API turns that into 400."""
    pdf = tmp_path / "fake.pdf"
    pdf.write_text("stub")
    ingest_query._embedder_for_id.cache_clear()
    ingest_query._chunker_for_id.cache_clear()
    ingest_query._vector_store_for_id.cache_clear()
    monkeypatch.setattr(ingest_query, "_embedder_for_id", lambda _id: FakeEmbedder())
    monkeypatch.setattr(document_processor, "parse_pdf", lambda path: _fake_sections())
    monkeypatch.setattr(ingest_query, "parse_pdf", lambda path: _fake_sections())

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]

    r = client.post(
        f"/datasets/{ds_id}/ingest",
        json={
            "path": str(pdf),
            "embedder": "bge:BAAI/bge-small-en-v1.5",
            "vector_store": "weaviate",
        },
    )
    assert r.status_code == 400, r.text


# ------------------------------------------------------- slice 16: PDF crops


def test_ingest_registers_document_and_query_surfaces_doc_id_and_bbox(
    db, monkeypatch, tmp_path
):
    """Slice 16: ingestion registers the source PDF in the documents table
    and decorates chunks with ``doc_id`` so the citation hover endpoint
    can resolve them. Retrieval results carry ``doc_id`` + ``bbox``."""
    pdf = tmp_path / "fake.pdf"
    pdf.write_text("stub")

    hits = [
        {
            "chunk_id": "c_1",
            "text": "hello world",
            "score": 0.9,
            "heading_path": ["Intro"],
            "page": 1,
            "doc_id": "abc123",
            "bbox": [10.0, 20.0, 100.0, 50.0],
        }
    ]
    _install_pipeline_fakes(monkeypatch, hits)

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]

    client.post(f"/datasets/{ds_id}/ingest", json={"path": str(pdf)})

    # The documents table now has a row for the ingested PDF.
    rows = db.execute("SELECT doc_id, source_path FROM documents").fetchall()
    assert len(rows) == 1
    assert rows[0]["source_path"] == str(pdf.resolve())

    # The retrieval response surfaces doc_id + bbox so the React side can
    # build the crop URL without a second round trip.
    q = client.post(f"/datasets/{ds_id}/query", json={"question": "what?"})
    assert q.status_code == 200, q.text
    chunk = q.json()["retrieved"][0]
    assert chunk["doc_id"] == "abc123"
    assert chunk["bbox"] == [10.0, 20.0, 100.0, 50.0]


def test_get_pdf_region_returns_png_for_registered_document(
    db, monkeypatch, tmp_path
):
    """Smoke: a registered doc + valid bbox returns a PNG via the cached renderer."""
    pdf = tmp_path / "doc.pdf"
    pdf.write_text("stub")

    # Register the document directly via the SQLite-backed service.
    from benchrag.documents.service import register_document

    doc_id = register_document(db, str(pdf))

    # Stub the renderer so the test doesn't depend on pypdfium2 being able
    # to open our throwaway file. ``FileResponse`` only needs an on-disk
    # target so we hand it back a tiny PNG-shaped sentinel.
    cache_root = tmp_path / "crops"
    cache_root.mkdir()
    cached = cache_root / "crop.png"
    cached.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)

    from benchrag.api import pdf_regions as pdf_regions_module

    monkeypatch.setattr(
        pdf_regions_module, "render_with_cache", lambda **kw: cached
    )

    client = TestClient(create_app())
    r = client.get(f"/pdf/{doc_id}/page/1/region?bbox=0,0,100,50")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/png"
    assert r.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_get_pdf_region_returns_404_for_unknown_doc_id(db):
    client = TestClient(create_app())
    r = client.get("/pdf/deadbeef/page/1/region?bbox=0,0,10,10")
    assert r.status_code == 404
    assert "deadbeef" in r.json()["detail"]


def test_get_pdf_region_returns_400_for_malformed_bbox(db, tmp_path):
    """The handler validates ``bbox`` before doing any disk IO."""
    pdf = tmp_path / "doc.pdf"
    pdf.write_text("stub")

    from benchrag.documents.service import register_document

    doc_id = register_document(db, str(pdf))

    client = TestClient(create_app())
    r = client.get(f"/pdf/{doc_id}/page/1/region?bbox=not,a,number,here")
    assert r.status_code == 400


def test_get_pdf_region_returns_404_when_source_missing_on_disk(db, tmp_path):
    """If the ingested PDF has since been deleted, the endpoint 404s
    cleanly rather than 500ing inside the renderer."""
    pdf = tmp_path / "vanished.pdf"
    pdf.write_text("stub")

    from benchrag.documents.service import register_document

    doc_id = register_document(db, str(pdf))
    pdf.unlink()  # gone after ingest

    client = TestClient(create_app())
    r = client.get(f"/pdf/{doc_id}/page/1/region?bbox=0,0,10,10")
    assert r.status_code == 404
    assert "missing on disk" in r.json()["detail"]


def test_query_routes_through_vector_store_axis(db, monkeypatch, tmp_path):
    """Querying after ingest into a non-default store goes to that store.

    Verifies the default-resolution path: a query that omits
    ``vector_store`` falls back to the dataset's latest done run, which
    means hits come from the fake we installed for that run's store.
    """
    pdf = tmp_path / "fake.pdf"
    pdf.write_text("stub")
    upserted = _install_pipeline_fakes(
        monkeypatch,
        retrieved_hits=[
            {"chunk_id": "c_42", "text": "hello", "score": 0.9, "heading_path": [], "page": 1}
        ],
    )

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]

    ingest_resp = client.post(
        f"/datasets/{ds_id}/ingest",
        json={
            "path": str(pdf),
            "embedder": "bge:BAAI/bge-small-en-v1.5",
            "vector_store": "pinecone",
        },
    ).json()
    assert ingest_resp["vector_store"] == "pinecone"

    q = client.post(
        f"/datasets/{ds_id}/query", json={"question": "what?"}
    )
    assert q.status_code == 200, q.text
    body = q.json()
    assert body["retrieved"][0]["chunk_id"] == "c_42"
    # The query landed against the same store the ingest used — there
    # is exactly one fake store backing this run, and it owns the
    # ingested collection.
    pine = upserted.for_store("pinecone")
    assert ingest_resp["collection"] in pine.upserted


# ----------------------------------------- slice 18: retrieve_compare spot-check


def test_retrieve_compare_returns_one_result_per_requested_retriever(
    db, monkeypatch, tmp_path
):
    """Slice 18: POST /datasets/:id/retrieve_compare returns one entry per
    retriever in the request, each carrying hits + stage_timings + trace_id."""
    pdf = tmp_path / "fake.pdf"
    pdf.write_text("stub")

    dense_hits = [
        {"chunk_id": "c_d", "text": "dense hit", "score": 0.9,
         "heading_path": ["A"], "page": 1, "doc_id": "d1", "bbox": [1.0, 2.0, 3.0, 4.0]},
    ]
    sparse_hits = [
        {"chunk_id": "c_s", "text": "sparse hit", "score": 4.0,
         "heading_path": ["B"], "page": 2},
    ]
    _install_pipeline_fakes(monkeypatch, retrieved_hits=dense_hits, sparse_hits=sparse_hits)

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]
    client.post(f"/datasets/{ds_id}/ingest", json={"path": str(pdf)})

    r = client.post(
        f"/datasets/{ds_id}/retrieve_compare",
        json={"question": "what?", "retrievers": ["dense", "bm25", "hybrid"]},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["question"] == "what?"
    assert [item["retriever"] for item in body["results"]] == ["dense", "bm25", "hybrid"]

    dense_item = body["results"][0]
    assert dense_item["hits"][0]["chunk_id"] == "c_d"
    # Slice 16 fields propagate through.
    assert dense_item["hits"][0]["doc_id"] == "d1"
    assert dense_item["hits"][0]["bbox"] == [1.0, 2.0, 3.0, 4.0]
    # Per-column stage timings come straight from the retriever sub-stages.
    assert any(t["stage_name"] == "embed_query" for t in dense_item["stage_timings"])
    assert isinstance(dense_item["trace_id"], int) and dense_item["trace_id"] > 0

    bm25_item = body["results"][1]
    assert bm25_item["hits"][0]["chunk_id"] == "c_s"
    assert any(t["stage_name"] == "sparse_search" for t in bm25_item["stage_timings"])

    # Each retriever writes its own Trace row (no shared trace_id).
    trace_ids = [item["trace_id"] for item in body["results"]]
    assert len(set(trace_ids)) == len(trace_ids)


def test_retrieve_compare_writes_traces_with_no_generation_fields(
    db, monkeypatch, tmp_path
):
    """Slice 18: a retrieval-only Trace has empty prompt/answer/generator."""
    pdf = tmp_path / "fake.pdf"
    pdf.write_text("stub")
    hits = [
        {"chunk_id": "c_1", "text": "hello", "score": 0.5, "heading_path": [], "page": 1}
    ]
    _install_pipeline_fakes(monkeypatch, hits)

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]
    client.post(f"/datasets/{ds_id}/ingest", json={"path": str(pdf)})

    r = client.post(
        f"/datasets/{ds_id}/retrieve_compare",
        json={"question": "q?", "retrievers": ["dense"]},
    )
    assert r.status_code == 200, r.text
    trace_id = r.json()["results"][0]["trace_id"]

    trace = client.get(f"/traces/{trace_id}").json()
    assert trace["retriever"] == "dense"
    assert trace["prompt"] == ""
    assert trace["answer"] == ""
    assert trace["generator"] == ""
    assert trace["prompt_tokens"] == 0
    assert trace["completion_tokens"] == 0
    # Retrieval results were still recorded on the Trace.
    assert trace["retrieval_results"][0]["chunk_id"] == "c_1"
    # Sub-stage timings (embed_query, dense_search) are promoted onto Trace.stages.
    stage_names = [s["stage_name"] for s in trace["stages"]]
    assert "embed_query" in stage_names
    assert "dense_search" in stage_names
    assert "generate" not in stage_names


def test_retrieve_compare_loads_cross_encoder_at_most_once(
    db, monkeypatch, tmp_path
):
    """Slice 18: hybrid_rerank's cross-encoder is loaded once per request
    even if the same retriever shows up multiple times. Single-load is
    important since the model is hundreds of MB; the API contract is
    "at most once per request"."""
    pdf = tmp_path / "fake.pdf"
    pdf.write_text("stub")
    hits = [
        {"chunk_id": "c_1", "text": "hello", "score": 0.9, "heading_path": [], "page": 1},
        {"chunk_id": "c_2", "text": "world", "score": 0.8, "heading_path": [], "page": 1},
    ]
    _install_pipeline_fakes(monkeypatch, hits, sparse_hits=hits)

    class CountingReranker:
        def predict(self, pairs):
            return [1.0 for _ in pairs]

    call_count = {"n": 0}

    def counting_factory():
        call_count["n"] += 1
        return CountingReranker()

    # Patch the default cross-encoder factory the endpoint reaches for.
    monkeypatch.setattr(ingest_query, "default_bge_reranker_factory", counting_factory)

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]
    client.post(f"/datasets/{ds_id}/ingest", json={"path": str(pdf)})

    r = client.post(
        f"/datasets/{ds_id}/retrieve_compare",
        json={
            "question": "q?",
            # hybrid_rerank twice in the same request — the factory
            # should still only be invoked once.
            "retrievers": ["hybrid_rerank", "hybrid_rerank"],
        },
    )
    assert r.status_code == 200, r.text
    assert call_count["n"] == 1


def test_retrieve_compare_unknown_dataset_returns_404(db):
    client = TestClient(create_app())
    r = client.post(
        "/datasets/9999/retrieve_compare",
        json={"question": "q?", "retrievers": ["dense"]},
    )
    assert r.status_code == 404


def test_retrieve_compare_empty_retrievers_returns_400(db, monkeypatch, tmp_path):
    _install_pipeline_fakes(monkeypatch, retrieved_hits=[])
    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]
    r = client.post(
        f"/datasets/{ds_id}/retrieve_compare",
        json={"question": "q?", "retrievers": []},
    )
    assert r.status_code == 400, r.text
