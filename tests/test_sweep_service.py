"""Tests for the Sweep + QueryCell persistence layer (slice 12)."""

from __future__ import annotations

import sqlite3

import pytest

from benchrag.store import db as db_module
from benchrag.sweep.planner import (
    CellEstimate,
    IngestionConfig,
    Plan,
    SweepSpec,
)
from benchrag.sweep.service import (
    SweepNotFoundError,
    create_sweep_from_plan,
    get_sweep,
    list_query_cells,
    list_sweeps,
)


@pytest.fixture
def db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    db_module.migrate(conn)
    yield conn
    conn.close()


def _make_dataset(conn, name="ds-1") -> int:
    cur = conn.execute(
        "INSERT INTO datasets(name, corpus_path, created_at) VALUES (?, ?, ?)",
        (name, "/p", 0),
    )
    return cur.lastrowid


def _plan(dataset_id: int) -> Plan:
    spec = SweepSpec(
        dataset_id=dataset_id,
        parsers=["docling"],
        chunkers=["structure:{}"],
        embedders=["bge:BAAI/bge-small-en-v1.5"],
        vector_stores=["local_qdrant"],
        retrievers=["dense", "bm25"],
        generators=["ollama:qwen2.5:7b-instruct"],
    )
    cells = [
        CellEstimate(
            parser="docling",
            chunker="structure:{}",
            embedder="bge:BAAI/bge-small-en-v1.5",
            vector_store="local_qdrant",
            retriever=r,
            generator="ollama:qwen2.5:7b-instruct",
            content_hash="abc123",
            estimate_runtime_ms=100.0,
            estimate_cost_usd=0.0,
        )
        for r in ["dense", "bm25"]
    ]
    return Plan(
        spec=spec,
        cells=cells,
        unique_ingestions=[
            IngestionConfig(
                parser="docling",
                chunker="structure:{}",
                embedder="bge:BAAI/bge-small-en-v1.5",
                vector_store="local_qdrant",
            )
        ],
        estimate_runtime_ms=200.0,
        estimate_cost_usd=0.0,
    )


def test_create_sweep_persists_row_and_cells(db):
    ds_id = _make_dataset(db)
    plan = _plan(ds_id)

    sweep = create_sweep_from_plan(db, plan)
    assert sweep.id is not None
    assert sweep.dataset_id == ds_id
    assert sweep.status == "queued"
    assert sweep.estimate_runtime_ms == 200.0
    assert sweep.estimate_cost_usd == 0.0

    cells = list_query_cells(db, sweep.id)
    assert len(cells) == 2
    assert all(c.status == "queued" for c in cells)
    assert all(c.sweep_id == sweep.id for c in cells)
    retrievers = sorted(c.retriever for c in cells)
    assert retrievers == ["bm25", "dense"]


def test_get_sweep_returns_persisted_sweep(db):
    ds_id = _make_dataset(db)
    plan = _plan(ds_id)
    sweep = create_sweep_from_plan(db, plan)

    fetched = get_sweep(db, sweep.id)
    assert fetched.id == sweep.id
    assert fetched.dataset_id == ds_id
    assert fetched.axes["retrievers"] == ["dense", "bm25"]


def test_get_sweep_raises_when_missing(db):
    with pytest.raises(SweepNotFoundError):
        get_sweep(db, 9999)


def test_list_sweeps_returns_in_id_order(db):
    ds_id = _make_dataset(db)
    a = create_sweep_from_plan(db, _plan(ds_id))
    b = create_sweep_from_plan(db, _plan(ds_id))

    rows = list_sweeps(db, ds_id)
    assert [r.id for r in rows] == [a.id, b.id]


def test_query_cells_round_trip_content_hash(db):
    ds_id = _make_dataset(db)
    plan = _plan(ds_id)
    sweep = create_sweep_from_plan(db, plan)
    cells = list_query_cells(db, sweep.id)
    assert all(c.content_hash == "abc123" for c in cells)


# Slice 22: optional judge override per sweep --------------------------------


def test_create_sweep_persists_judge_when_provided(db):
    ds_id = _make_dataset(db)
    plan = _plan(ds_id)
    sweep = create_sweep_from_plan(
        db, plan, judge="ollama:qwen2.5:7b-instruct"
    )
    assert sweep.judge == "ollama:qwen2.5:7b-instruct"

    fetched = get_sweep(db, sweep.id)
    assert fetched.judge == "ollama:qwen2.5:7b-instruct"


def test_create_sweep_defaults_judge_to_none(db):
    ds_id = _make_dataset(db)
    plan = _plan(ds_id)
    sweep = create_sweep_from_plan(db, plan)
    assert sweep.judge is None
    assert get_sweep(db, sweep.id).judge is None
