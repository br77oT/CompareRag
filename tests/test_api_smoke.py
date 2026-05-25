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
from benchrag.api import ingest_query
from benchrag.api import traces as traces_api
from benchrag.datasets.service import collection_name_for
from benchrag.generation import ollama as ollama_gen
from benchrag.ingestion import document_processor
from benchrag.ingestion.chunker import Section
from benchrag.main import create_app
from benchrag.store import db as db_module
from benchrag.store import qdrant as qdrant_store


class FakeEmbedder:
    dimension = 4

    def embed(self, texts):
        # Deterministic, non-normalized — just enough shape for routing.
        return [[float(len(t)), 0.0, 0.0, 0.0] for t in texts]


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
    yield conn
    conn.close()


def _install_pipeline_fakes(monkeypatch, retrieved_hits):
    monkeypatch.setattr(ingest_query, "_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(document_processor, "parse_pdf", lambda path: _fake_sections())
    monkeypatch.setattr(ingest_query, "parse_pdf", lambda path: _fake_sections())

    upserted: dict[str, dict] = {}

    def fake_ensure(name, dim):
        upserted.setdefault(name, {"dim": dim, "chunks": []})

    def fake_upsert(name, chunks, vectors):
        upserted[name]["chunks"].extend(chunks)

    def fake_search(name, qvec, k):
        return retrieved_hits[:k]

    monkeypatch.setattr(qdrant_store, "ensure_collection", fake_ensure)
    monkeypatch.setattr(qdrant_store, "upsert_chunks", fake_upsert)
    monkeypatch.setattr(qdrant_store, "search_dense", fake_search)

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
    return upserted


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
    assert body["collection"] == collection_name_for(ds_id)
    # Confirms a per-dataset Qdrant collection was created.
    assert collection_name_for(ds_id) in upserted

    r = client.post(f"/datasets/{ds_id}/query", json={"question": "what?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == "stub answer"
    assert body["retrieved"][0]["chunk_id"] == "c_1"
    # Slice 03: every query writes a Trace row and surfaces its id.
    assert isinstance(body["trace_id"], int) and body["trace_id"] > 0


def test_query_writes_trace_with_embed_retrieve_generate_stages(db, monkeypatch, tmp_path):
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
    assert stage_names == ["embed_query", "retrieve", "generate"]
    for s in trace["stages"]:
        assert s["duration_ms"] >= 0
        assert "started_at" in s
    assert trace["retrieval_results"][0]["chunk_id"] == "c_1"
    assert "Question: what?" in trace["prompt"]
    assert trace["answer"] == "stub answer"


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
    monkeypatch.setattr(ingest_query, "_embedder", lambda: FakeEmbedder())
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


def test_delete_dataset_cleans_up_qdrant_collection(db, monkeypatch, tmp_path):
    _install_pipeline_fakes(monkeypatch, retrieved_hits=[])

    deleted: list[str] = []
    monkeypatch.setattr(qdrant_store, "delete_collection", lambda name: deleted.append(name))

    client = TestClient(create_app())
    r = client.post("/datasets", json={"name": "ds", "corpus_path": str(tmp_path)})
    ds_id = r.json()["id"]

    r = client.delete(f"/datasets/{ds_id}")
    assert r.status_code == 204
    assert deleted == [collection_name_for(ds_id)]
