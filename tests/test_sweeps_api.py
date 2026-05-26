"""Smoke tests for the slice-12 sweep API endpoints.

The planner + service modules are unit-tested elsewhere. This file
only verifies that the route handlers wire the input request through
to the planner and persist the result correctly — the round-trip the
React Sweep page depends on.
"""

from __future__ import annotations

import sqlite3

import pytest
from fastapi.testclient import TestClient

from benchrag.api import datasets as datasets_api
from benchrag.api import ingest_query
from benchrag.api import sweeps as sweeps_api
from benchrag.main import create_app
from benchrag.store import db as db_module


@pytest.fixture
def db(monkeypatch) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    db_module.migrate(conn)
    monkeypatch.setattr(db_module, "connect", lambda: conn)
    monkeypatch.setattr(datasets_api, "connect", lambda: conn)
    monkeypatch.setattr(ingest_query, "connect", lambda: conn)
    monkeypatch.setattr(sweeps_api, "connect", lambda: conn)
    yield conn
    conn.close()


def _make_dataset(conn, name="ds-sweep") -> int:
    cur = conn.execute(
        "INSERT INTO datasets(name, corpus_path, created_at) VALUES (?, ?, ?)",
        (name, "/p", 0),
    )
    return cur.lastrowid


def _axes(**overrides):
    base = dict(
        parsers=["docling"],
        chunkers=["structure:{}"],
        embedders=["bge:BAAI/bge-small-en-v1.5"],
        vector_stores=["local_qdrant"],
        retrievers=["dense", "bm25"],
        generators=["ollama:qwen2.5:7b-instruct"],
    )
    base.update(overrides)
    return base


def test_plan_returns_estimate_without_persisting(db):
    ds_id = _make_dataset(db)
    client = TestClient(create_app())

    r = client.post(
        f"/datasets/{ds_id}/sweeps/plan",
        json={"axes": _axes()},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    # 1×1×1×1×2×1 = 2 cells, 1 unique ingestion, 0 cached.
    assert body["total_cells"] == 2
    assert body["unique_ingestions_count"] == 1
    assert body["cached_ingestions_count"] == 0
    assert body["new_ingestions_count"] == 1
    assert body["estimate_runtime_ms"] > 0
    assert body["axes"]["retrievers"] == ["dense", "bm25"]
    # Nothing persisted yet.
    rows = db.execute("SELECT COUNT(*) FROM sweeps").fetchone()[0]
    assert rows == 0


def test_create_sweep_persists_queued_cells(db):
    ds_id = _make_dataset(db)
    client = TestClient(create_app())

    r = client.post(f"/datasets/{ds_id}/sweeps", json={"axes": _axes()})
    assert r.status_code == 200, r.text
    sweep = r.json()
    assert sweep["dataset_id"] == ds_id
    assert sweep["status"] == "queued"

    cells = client.get(f"/sweeps/{sweep['id']}/cells").json()
    assert len(cells) == 2
    assert {c["status"] for c in cells} == {"queued"}
    assert {c["retriever"] for c in cells} == {"dense", "bm25"}


def test_list_sweeps_for_dataset(db):
    ds_id = _make_dataset(db)
    client = TestClient(create_app())

    client.post(f"/datasets/{ds_id}/sweeps", json={"axes": _axes()})
    client.post(f"/datasets/{ds_id}/sweeps", json={"axes": _axes()})

    rows = client.get(f"/datasets/{ds_id}/sweeps").json()
    assert len(rows) == 2


def test_create_sweep_with_zero_cells_422(db):
    ds_id = _make_dataset(db)
    client = TestClient(create_app())

    # Empty retrievers collapses the cross-product to 0.
    r = client.post(
        f"/datasets/{ds_id}/sweeps",
        json={"axes": _axes(retrievers=[])},
    )
    assert r.status_code == 422


def test_plan_recognizes_existing_ingestion_as_cached(db):
    ds_id = _make_dataset(db)
    # Seed a "done" ingestion run matching one of the planned tuples.
    from benchrag.ingestion.runs import start_ingestion_run, complete_ingestion_run

    run = start_ingestion_run(
        db,
        dataset_id=ds_id,
        parser="docling",
        chunker_id="structure:{}",
        embedder_id="bge:BAAI/bge-small-en-v1.5",
        vector_store_id="local_qdrant",
    )
    complete_ingestion_run(db, run.id, timings={"parse": 10}, chunks_ingested=3)

    client = TestClient(create_app())
    r = client.post(f"/datasets/{ds_id}/sweeps/plan", json={"axes": _axes()})
    body = r.json()
    assert body["cached_ingestions_count"] == 1
    assert body["new_ingestions_count"] == 0


def test_plan_unknown_dataset_404(db):
    client = TestClient(create_app())
    r = client.post("/datasets/9999/sweeps/plan", json={"axes": _axes()})
    assert r.status_code == 404


def test_get_sweep_unknown_id_404(db):
    client = TestClient(create_app())
    r = client.get("/sweeps/9999")
    assert r.status_code == 404


# Slice 13: /run, /cancel, /events smoke ----------------------------------


def _stub_cell_runner_module(monkeypatch):
    """Replace the executor's real cell runner with a fast in-memory one
    so the API smoke tests don't try to ingest, retrieve, or generate.
    """
    from benchrag.api import sweeps as sweeps_api
    from benchrag.sweep.executor import CellResult

    def fake_runner(cell, *, emit_stage):
        emit_stage("retrieve", 1.0)
        return CellResult(
            qa_score=0.5,
            connection_score=None,
            claim_score=None,
            total_latency_ms=2.0,
            cost_usd=0.0,
            stage_timings_ms={"retrieve": 1.0},
        )

    monkeypatch.setattr(sweeps_api, "_build_cell_runner", lambda dataset_id: fake_runner)


def test_run_sweep_drives_cells_to_done(db, monkeypatch):
    _stub_cell_runner_module(monkeypatch)
    ds_id = _make_dataset(db)
    client = TestClient(create_app())

    sweep = client.post(f"/datasets/{ds_id}/sweeps", json={"axes": _axes()}).json()

    r = client.post(f"/sweeps/{sweep['id']}/run")
    assert r.status_code == 200, r.text

    cells = client.get(f"/sweeps/{sweep['id']}/cells").json()
    assert {c["status"] for c in cells} == {"done"}
    refreshed = client.get(f"/sweeps/{sweep['id']}").json()
    assert refreshed["status"] == "done"


def test_run_sweep_404(db):
    client = TestClient(create_app())
    r = client.post("/sweeps/9999/run")
    assert r.status_code == 404


def test_cancel_sweep_sets_status(db):
    ds_id = _make_dataset(db)
    client = TestClient(create_app())

    sweep = client.post(f"/datasets/{ds_id}/sweeps", json={"axes": _axes()}).json()
    r = client.post(f"/sweeps/{sweep['id']}/cancel")
    assert r.status_code == 200, r.text

    refreshed = client.get(f"/sweeps/{sweep['id']}").json()
    assert refreshed["status"] == "cancelling"


def test_events_stream_emits_lifecycle_events(db, monkeypatch):
    """Smoke-test the SSE endpoint by running the sweep first (events go
    into the bus' replay buffer) and then connecting — the stream should
    immediately yield the buffered events.
    """
    _stub_cell_runner_module(monkeypatch)
    ds_id = _make_dataset(db)
    client = TestClient(create_app())

    sweep = client.post(f"/datasets/{ds_id}/sweeps", json={"axes": _axes()}).json()
    client.post(f"/sweeps/{sweep['id']}/run")

    with client.stream("GET", f"/sweeps/{sweep['id']}/events") as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        chunks: list[str] = []
        for chunk in resp.iter_text():
            chunks.append(chunk)
            if "sweep_done" in chunk:
                break
        body = "".join(chunks)
        assert "cell_started" in body
        assert "sweep_done" in body
