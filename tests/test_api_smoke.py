"""Smoke tests for the walking-skeleton API.

We stub the external boundaries (PDF parser, embedder, Qdrant, Ollama) and
check the route wires them together. Per PRD §Testing Decisions, thin layers
get smoke tests at most.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from benchrag.api import ingest_query
from benchrag.generation import ollama as ollama_gen
from benchrag.ingestion import document_processor
from benchrag.ingestion.chunker import Section
from benchrag.main import create_app
from benchrag.store import qdrant as qdrant_store


class FakeEmbedder:
    dimension = 4

    def embed(self, texts):
        # Deterministic, non-normalized — just enough shape for routing.
        return [[float(len(t)), 0.0, 0.0, 0.0] for t in texts]


def _install_fakes(monkeypatch, retrieved_hits):
    monkeypatch.setattr(ingest_query, "_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(document_processor, "parse_pdf", lambda path: _fake_sections())
    monkeypatch.setattr(ingest_query, "parse_pdf", lambda path: _fake_sections())

    upserted = {}

    def fake_ensure(name, dim):
        upserted.setdefault(name, {"dim": dim, "chunks": []})

    def fake_upsert(name, chunks, vectors):
        upserted[name]["chunks"].extend(chunks)

    def fake_search(name, qvec, k):
        return retrieved_hits[:k]

    monkeypatch.setattr(qdrant_store, "ensure_collection", fake_ensure)
    monkeypatch.setattr(qdrant_store, "upsert_chunks", fake_upsert)
    monkeypatch.setattr(qdrant_store, "search_dense", fake_search)
    # routes imported the symbol directly via `from benchrag.store import qdrant`,
    # so patching the package module above suffices.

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


def test_ingest_then_query_round_trip(monkeypatch, tmp_path):
    pdf = tmp_path / "fake.pdf"
    pdf.write_text("not really a pdf, parse_pdf is stubbed")

    hits = [
        {"chunk_id": "c_1", "text": "hello world", "score": 0.9, "heading_path": ["Intro"], "page": 1}
    ]
    _install_fakes(monkeypatch, hits)

    client = TestClient(create_app())
    r = client.post("/ingest", json={"path": str(pdf)})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["chunks_ingested"] >= 1

    r = client.post("/query", json={"question": "what?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == "stub answer"
    assert body["retrieved"][0]["chunk_id"] == "c_1"


def test_ingest_missing_file_returns_404(monkeypatch):
    monkeypatch.setattr(ingest_query, "_embedder", lambda: FakeEmbedder())
    client = TestClient(create_app())
    r = client.post("/ingest", json={"path": "/nope/does/not/exist.pdf"})
    assert r.status_code == 404


def test_query_with_no_documents_returns_409(monkeypatch):
    _install_fakes(monkeypatch, retrieved_hits=[])
    client = TestClient(create_app())
    r = client.post("/query", json={"question": "anything?"})
    assert r.status_code == 409
