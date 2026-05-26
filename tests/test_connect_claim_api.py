"""Smoke tests for the slice-14 Chat-mode + eval API endpoints.

Mirrors ``test_evals_api.py``: in-memory SQLite, fake embedder /
vector store / generator, golden files seeded under tmp_path. The
chat-mode endpoints (``/connect``, ``/claim``) only need a fake
generator that emits a structured JSON envelope; the
``/evals/connect`` + ``/evals/claim`` endpoints additionally need the
goldens on disk.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from benchrag.api import dimensions as dimensions_api
from benchrag.api import datasets as datasets_api
from benchrag.api import evals as evals_api
from benchrag.api import ingest_query
from benchrag.api import traces as traces_api
from benchrag.generation.base import GeneratedResponse
from benchrag.main import create_app
from benchrag.store import db as db_module


class _FakeEmbedder:
    dimension = 4
    embedder_id = "bge:BAAI/bge-small-en-v1.5"

    def embed(self, texts):
        return [[float(len(t)), 0.0, 0.0, 0.0] for t in texts]

    def embed_with_usage(self, texts):
        from benchrag.embedding.base import EmbedResult

        return EmbedResult(vectors=self.embed(texts), prompt_tokens=0)


class _FakeStore:
    vector_store_id = "local_qdrant"

    def __init__(self, hits):
        self._hits = hits

    def native_collection_name(self, n):
        return n

    def ensure_collection(self, n, d):
        pass

    def upsert(self, *a, **k):
        pass

    def search_dense(self, name, query_vector, k):
        return self._hits[:k]

    def search_sparse(self, name, sparse_vector, k):
        return self._hits[:k]

    def delete_collection(self, n):
        pass


class _FakeGenerator:
    def __init__(self, answers, generator_id="ollama:fake"):
        self._answers = list(answers)
        self.generator_id = generator_id

    def chat(self, messages, **_):
        return GeneratedResponse(
            answer=self._answers.pop(0),
            model="fake",
            generator_id=self.generator_id,
        )


@pytest.fixture
def db(monkeypatch) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    db_module.migrate(conn)
    monkeypatch.setattr(db_module, "connect", lambda: conn)
    monkeypatch.setattr(datasets_api, "connect", lambda: conn)
    monkeypatch.setattr(ingest_query, "connect", lambda: conn)
    monkeypatch.setattr(traces_api, "connect", lambda: conn)
    monkeypatch.setattr(dimensions_api, "connect", lambda: conn)
    monkeypatch.setattr(evals_api, "connect", lambda: conn)
    yield conn
    conn.close()


def _install_fakes(monkeypatch, *, hits, goldens_root: Path | None = None, generator_answers=None):
    ingest_query._embedder_for_id.cache_clear()
    ingest_query._vector_store_for_id.cache_clear()
    monkeypatch.setattr(ingest_query, "_embedder_for_id", lambda _id: _FakeEmbedder())
    monkeypatch.setattr(ingest_query, "_vector_store_for_id", lambda _id: _FakeStore(hits))

    fake_gen = _FakeGenerator(answers=generator_answers or [])
    monkeypatch.setattr(dimensions_api, "_build_generator", lambda _id: fake_gen)
    monkeypatch.setattr(dimensions_api, "_build_judge", lambda _id: _FakeGenerator(answers=['{"score": 1.0}'] * 50))
    if goldens_root is not None:
        monkeypatch.setattr(dimensions_api, "_goldens_root", lambda: goldens_root)


def _make_dataset(conn, name="ds-dim") -> int:
    cur = conn.execute(
        "INSERT INTO datasets(name, corpus_path, created_at) VALUES (?, ?, ?)",
        (name, "/p", 0),
    )
    return cur.lastrowid


def test_connect_endpoint_returns_connection_report(db, monkeypatch):
    ds_id = _make_dataset(db, name="ds-connect")
    hits = [
        {"chunk_id": "c_1", "text": "x", "score": 0.9, "heading_path": [], "page": 1}
    ]
    answer = json.dumps(
        {
            "idea_a": "a",
            "idea_b": "b",
            "links": [
                {
                    "claim": "they relate",
                    "confidence": 0.8,
                    "evidence": [{"chunk_id": "c_1", "quote": "x"}],
                }
            ],
            "no_connection_found": False,
        }
    )
    _install_fakes(monkeypatch, hits=hits, generator_answers=[answer])

    client = TestClient(create_app())
    r = client.post(f"/datasets/{ds_id}/connect", json={"idea_a": "a", "idea_b": "b"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["idea_a"] == "a"
    assert len(body["links"]) == 1
    assert body["links"][0]["claim"] == "they relate"


def test_claim_endpoint_returns_verdict(db, monkeypatch):
    ds_id = _make_dataset(db, name="ds-claim")
    hits = [
        {"chunk_id": "c_1", "text": "x", "score": 0.9, "heading_path": [], "page": 1}
    ]
    answer = json.dumps(
        {
            "claim": "X is true",
            "stance": "supported",
            "confidence": 0.9,
            "rationale": "see c_1",
            "evidence": [{"chunk_id": "c_1", "quote": "x", "label": "support"}],
        }
    )
    _install_fakes(monkeypatch, hits=hits, generator_answers=[answer])

    client = TestClient(create_app())
    r = client.post(f"/datasets/{ds_id}/claim", json={"claim": "X is true"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["stance"] == "supported"
    assert body["evidence"][0]["label"] == "support"


def test_connect_eval_persists_connection_score(db, monkeypatch, tmp_path):
    ds_id = _make_dataset(db, name="ds-eval-conn")
    hits = [
        {"chunk_id": "c_1", "text": "x", "score": 0.9, "heading_path": [], "page": 1},
        {"chunk_id": "c_2", "text": "y", "score": 0.8, "heading_path": [], "page": 1},
    ]
    # Golden expects a link covering c_1, c_2.
    g_path = tmp_path / "ds-eval-conn" / "golden" / "connections.json"
    g_path.parent.mkdir(parents=True)
    g_path.write_text(
        json.dumps(
            [
                {
                    "id": "conn-1",
                    "idea_a": "a",
                    "idea_b": "b",
                    "expected_links": [
                        {"claim_summary": "they relate", "expected_chunk_ids": ["c_1", "c_2"]}
                    ],
                }
            ]
        )
    )
    # Prediction perfectly covers the golden.
    answer = json.dumps(
        {
            "idea_a": "a",
            "idea_b": "b",
            "links": [
                {
                    "claim": "they relate",
                    "confidence": 0.9,
                    "evidence": [
                        {"chunk_id": "c_1", "quote": "x"},
                        {"chunk_id": "c_2", "quote": "y"},
                    ],
                }
            ],
        }
    )
    _install_fakes(monkeypatch, hits=hits, goldens_root=tmp_path, generator_answers=[answer])

    client = TestClient(create_app())
    r = client.post(f"/datasets/{ds_id}/evals/connect", json={"retriever": "dense"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["dimension"] == "connection"
    assert body["connection_score"] == 1.0

    # Row also appears in /results.
    r = client.get(f"/datasets/{ds_id}/results")
    rows = r.json()
    assert any(row["dimension"] == "connection" for row in rows)


def test_claim_eval_persists_claim_score(db, monkeypatch, tmp_path):
    ds_id = _make_dataset(db, name="ds-eval-claim")
    hits = [
        {"chunk_id": "c_1", "text": "x", "score": 0.9, "heading_path": [], "page": 1}
    ]
    g_path = tmp_path / "ds-eval-claim" / "golden" / "claims.json"
    g_path.parent.mkdir(parents=True)
    g_path.write_text(
        json.dumps(
            [
                {
                    "id": "claim-1",
                    "claim": "X is true",
                    "expected_stance": "supported",
                    "expected_evidence": [{"chunk_id": "c_1", "label": "support"}],
                }
            ]
        )
    )
    answer = json.dumps(
        {
            "claim": "X is true",
            "stance": "supported",
            "confidence": 0.9,
            "rationale": "see c_1",
            "evidence": [{"chunk_id": "c_1", "quote": "x", "label": "support"}],
        }
    )
    _install_fakes(monkeypatch, hits=hits, goldens_root=tmp_path, generator_answers=[answer])

    client = TestClient(create_app())
    r = client.post(f"/datasets/{ds_id}/evals/claim", json={"retriever": "dense"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["dimension"] == "claim"
    assert body["claim_score"] == 1.0


def test_connect_eval_404_when_no_goldens(db, monkeypatch, tmp_path):
    ds_id = _make_dataset(db, name="ds-empty-conn")
    _install_fakes(monkeypatch, hits=[], goldens_root=tmp_path, generator_answers=[])

    client = TestClient(create_app())
    r = client.post(f"/datasets/{ds_id}/evals/connect", json={"retriever": "dense"})
    assert r.status_code == 404


def test_claim_eval_404_when_no_goldens(db, monkeypatch, tmp_path):
    ds_id = _make_dataset(db, name="ds-empty-claim")
    _install_fakes(monkeypatch, hits=[], goldens_root=tmp_path, generator_answers=[])

    client = TestClient(create_app())
    r = client.post(f"/datasets/{ds_id}/evals/claim", json={"retriever": "dense"})
    assert r.status_code == 404
