"""Smoke tests for the goldens CRUD + synthesize API (slice 17).

Three dimensions (qa, connections, claims) share the same shape: GET
the on-disk list, PUT a replacement list, and (qa only) POST a
synthesize trigger that appends generated entries.

Tests use a per-test ``tmp_path`` as the goldens root and monkeypatch
the synth helper so the API smoke test doesn't pull in tiktoken,
docling, or a real generator.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from benchrag.api import datasets as datasets_api
from benchrag.api import goldens as goldens_api
from benchrag.claims.golden import GoldenClaim
from benchrag.connections.golden import GoldenConnection, GoldenLink
from benchrag.evals.golden import GoldenQA
from benchrag.main import create_app
from benchrag.store import db as db_module


@pytest.fixture
def db(monkeypatch) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    db_module.migrate(conn)
    monkeypatch.setattr(db_module, "connect", lambda: conn)
    monkeypatch.setattr(datasets_api, "connect", lambda: conn)
    monkeypatch.setattr(goldens_api, "connect", lambda: conn)
    yield conn
    conn.close()


@pytest.fixture
def goldens_root(tmp_path: Path, monkeypatch) -> Path:
    """Point the goldens API at ``tmp_path`` instead of data/datasets/."""
    monkeypatch.setattr(goldens_api, "_goldens_root", lambda: tmp_path)
    return tmp_path


def _make_dataset(conn: sqlite3.Connection, name: str = "ds-17") -> int:
    cur = conn.execute(
        "INSERT INTO datasets(name, corpus_path, created_at) VALUES (?, ?, ?)",
        (name, "/p/corpus.pdf", 0),
    )
    return cur.lastrowid


# --- QA ---------------------------------------------------------------


def test_get_qa_goldens_empty_when_missing(db, goldens_root):
    ds_id = _make_dataset(db)
    client = TestClient(create_app())
    r = client.get(f"/datasets/{ds_id}/goldens/qa")
    assert r.status_code == 200, r.text
    assert r.json() == []


def test_put_qa_goldens_round_trips(db, goldens_root):
    ds_id = _make_dataset(db, name="ds-qa")
    client = TestClient(create_app())
    entries = [
        GoldenQA(
            id="qa-1",
            question="what?",
            answer_texts=["x"],
            answer_chunk_ids=["c_1"],
            difficulty="easy",
            tags=["t"],
            source="curated",
            notes="hand",
        ).model_dump(),
    ]
    r = client.put(f"/datasets/{ds_id}/goldens/qa", json=entries)
    assert r.status_code == 200, r.text
    assert r.json()[0]["id"] == "qa-1"

    # Round-trip via GET.
    r = client.get(f"/datasets/{ds_id}/goldens/qa")
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body) == 1
    assert body[0]["question"] == "what?"
    assert body[0]["source"] == "curated"

    # Round-trip on disk.
    on_disk = (goldens_root / "ds-qa" / "golden" / "qa.json").read_text()
    assert "qa-1" in on_disk


def test_put_qa_goldens_rejects_invalid_enum(db, goldens_root):
    ds_id = _make_dataset(db)
    client = TestClient(create_app())
    bad = [
        {
            "id": "qa-1",
            "question": "?",
            "answer_texts": [],
            "answer_chunk_ids": [],
            "difficulty": "trivial",  # not in the enum
        }
    ]
    r = client.put(f"/datasets/{ds_id}/goldens/qa", json=bad)
    assert r.status_code == 422


def test_synthesize_qa_appends_to_file(db, goldens_root, monkeypatch):
    ds_id = _make_dataset(db, name="ds-syn")
    # The synth helper is monkeypatched so the smoke test doesn't pull
    # parse_pdf / tiktoken / Ollama. It just returns whatever entries
    # we ask for; the endpoint's job is to append + return them.
    fake = [
        GoldenQA(
            id="qa-001",
            question="what is x?",
            answer_texts=["x is a thing"],
            answer_chunk_ids=["c_1"],
        ),
        GoldenQA(
            id="qa-002",
            question="what is y?",
            answer_texts=["y is another thing"],
            answer_chunk_ids=["c_2"],
        ),
    ]
    called: dict[str, object] = {}

    def fake_synth(*, dataset_id, dataset_name, n, seed=None):
        called["dataset_id"] = dataset_id
        called["dataset_name"] = dataset_name
        called["n"] = n
        called["seed"] = seed
        return fake

    monkeypatch.setattr(goldens_api, "_synthesize_qa", fake_synth)

    client = TestClient(create_app())
    r = client.post(
        f"/datasets/{ds_id}/goldens/qa/synthesize",
        json={"n": 2, "seed": 7},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert [e["id"] for e in body] == ["qa-001", "qa-002"]

    # The helper got the dataset's id + name + n. ``dataset_id`` is the
    # primary lookup key (slice 20 reuses ingested chunks instead of
    # re-parsing the corpus folder).
    assert called == {
        "dataset_id": ds_id,
        "dataset_name": "ds-syn",
        "n": 2,
        "seed": 7,
    }

    # Subsequent GET reflects the appended entries.
    r = client.get(f"/datasets/{ds_id}/goldens/qa")
    assert r.status_code == 200, r.text
    assert len(r.json()) == 2


def test_synthesize_qa_requires_done_ingestion(db, goldens_root):
    """Without a done IngestionRun there are no chunks to sample from.

    Slice 20: surface a structured 4xx pointing the operator at Ingest
    rather than the 500 IsADirectoryError that the old parse_pdf(folder)
    path produced.
    """
    ds_id = _make_dataset(db, name="ds-no-ingest")
    client = TestClient(create_app())
    r = client.post(
        f"/datasets/{ds_id}/goldens/qa/synthesize",
        json={"n": 3},
    )
    assert r.status_code == 409, r.text
    detail = r.json()["detail"]
    assert "ingest" in detail.lower()


def test_synthesize_qa_preserves_existing_entries(db, goldens_root, monkeypatch):
    ds_id = _make_dataset(db, name="ds-append")
    client = TestClient(create_app())
    # Seed one curated entry already on disk.
    seed_entries = [
        GoldenQA(
            id="qa-curated",
            question="?",
            answer_texts=["a"],
            answer_chunk_ids=["c_1"],
            source="curated",
        ).model_dump(),
    ]
    client.put(f"/datasets/{ds_id}/goldens/qa", json=seed_entries)

    def fake_synth(**_):
        return [
            GoldenQA(
                id="qa-syn-1",
                question="syn?",
                answer_texts=["b"],
                answer_chunk_ids=["c_2"],
            )
        ]

    monkeypatch.setattr(goldens_api, "_synthesize_qa", fake_synth)

    r = client.post(
        f"/datasets/{ds_id}/goldens/qa/synthesize",
        json={"n": 1},
    )
    assert r.status_code == 200, r.text
    # Endpoint returns just the newly synthesized entries.
    assert [e["id"] for e in r.json()] == ["qa-syn-1"]

    # But GET reflects both the curated + the synthetic entries.
    r = client.get(f"/datasets/{ds_id}/goldens/qa")
    ids = [e["id"] for e in r.json()]
    assert ids == ["qa-curated", "qa-syn-1"]


def test_synthesize_qa_validates_n_positive(db, goldens_root, monkeypatch):
    ds_id = _make_dataset(db)
    monkeypatch.setattr(goldens_api, "_synthesize_qa", lambda **_: [])
    client = TestClient(create_app())
    r = client.post(
        f"/datasets/{ds_id}/goldens/qa/synthesize",
        json={"n": 0},
    )
    assert r.status_code == 422


# --- Connections -----------------------------------------------------


def test_get_connection_goldens_empty(db, goldens_root):
    ds_id = _make_dataset(db)
    client = TestClient(create_app())
    r = client.get(f"/datasets/{ds_id}/goldens/connections")
    assert r.status_code == 200
    assert r.json() == []


def test_put_connection_goldens_round_trips(db, goldens_root):
    ds_id = _make_dataset(db, name="ds-conn")
    client = TestClient(create_app())
    entries = [
        GoldenConnection(
            id="conn-1",
            idea_a="a",
            idea_b="b",
            expected_links=[
                GoldenLink(claim_summary="a links to b", expected_chunk_ids=["c_1"])
            ],
            notes="n",
        ).model_dump(),
    ]
    r = client.put(f"/datasets/{ds_id}/goldens/connections", json=entries)
    assert r.status_code == 200, r.text
    r = client.get(f"/datasets/{ds_id}/goldens/connections")
    body = r.json()
    assert body[0]["id"] == "conn-1"
    assert body[0]["expected_links"][0]["claim_summary"] == "a links to b"
    on_disk = (
        goldens_root / "ds-conn" / "golden" / "connections.json"
    ).read_text()
    assert "conn-1" in on_disk


# --- Claims ----------------------------------------------------------


def test_get_claim_goldens_empty(db, goldens_root):
    ds_id = _make_dataset(db)
    client = TestClient(create_app())
    r = client.get(f"/datasets/{ds_id}/goldens/claims")
    assert r.status_code == 200
    assert r.json() == []


def test_put_claim_goldens_round_trips(db, goldens_root):
    ds_id = _make_dataset(db, name="ds-claim")
    client = TestClient(create_app())
    entries = [
        GoldenClaim(
            id="claim-1",
            claim="The sky is blue.",
            expected_stance="supported",
            expected_evidence=[
                {"chunk_id": "c_1", "label": "support"},
                {"chunk_id": "c_2", "label": "neutral"},
            ],
            notes="hand",
        ).model_dump(mode="json"),
    ]
    r = client.put(f"/datasets/{ds_id}/goldens/claims", json=entries)
    assert r.status_code == 200, r.text
    r = client.get(f"/datasets/{ds_id}/goldens/claims")
    body = r.json()
    assert body[0]["id"] == "claim-1"
    assert body[0]["expected_stance"] == "supported"
    on_disk = (goldens_root / "ds-claim" / "golden" / "claims.json").read_text()
    assert "claim-1" in on_disk


def test_put_claim_goldens_rejects_invalid_stance(db, goldens_root):
    ds_id = _make_dataset(db)
    client = TestClient(create_app())
    bad = [
        {
            "id": "claim-x",
            "claim": "?",
            "expected_stance": "maybe",  # not in the enum
            "expected_evidence": [],
        }
    ]
    r = client.put(f"/datasets/{ds_id}/goldens/claims", json=bad)
    assert r.status_code == 422


# --- 404s ------------------------------------------------------------


def test_get_qa_unknown_dataset_404(db, goldens_root):
    client = TestClient(create_app())
    r = client.get("/datasets/9999/goldens/qa")
    assert r.status_code == 404


def test_put_connections_unknown_dataset_404(db, goldens_root):
    client = TestClient(create_app())
    r = client.put("/datasets/9999/goldens/connections", json=[])
    assert r.status_code == 404


def test_synthesize_unknown_dataset_404(db, goldens_root, monkeypatch):
    monkeypatch.setattr(goldens_api, "_synthesize_qa", lambda **_: [])
    client = TestClient(create_app())
    r = client.post("/datasets/9999/goldens/qa/synthesize", json={"n": 1})
    assert r.status_code == 404
