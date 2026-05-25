"""Unit tests for the Trace SQLite service.

Mirrors :mod:`tests.test_datasets_service` — pure functions taking a
connection so they can run against ``:memory:``.
"""

from __future__ import annotations

import sqlite3

import pytest

from benchrag.store import db as db_module
from benchrag.traces.models import Trace
from benchrag.traces.service import TraceNotFoundError, get_trace, save_trace


@pytest.fixture
def conn() -> sqlite3.Connection:
    c = sqlite3.connect(":memory:", check_same_thread=False)
    c.row_factory = sqlite3.Row
    db_module.migrate(c)
    # The trace foreign-keys to a dataset, so insert one for the tests.
    c.execute(
        "INSERT INTO datasets(id, name, corpus_path, created_at) VALUES (1, 'ds', '/tmp', 0)"
    )
    c.commit()
    yield c
    c.close()


def _sample_stages() -> list[dict]:
    return [
        {"stage_name": "embed_query", "started_at": 1.0, "duration_ms": 12},
        {"stage_name": "retrieve", "started_at": 1.012, "duration_ms": 34},
        {"stage_name": "generate", "started_at": 1.046, "duration_ms": 800},
    ]


def _sample_retrieval() -> list[dict]:
    return [
        {"chunk_id": "c_1", "text": "hello", "score": 0.91, "heading_path": ["S"], "page": 1},
    ]


def test_save_trace_returns_a_row_with_a_generated_id(conn):
    trace = save_trace(
        conn,
        dataset_id=1,
        stages=_sample_stages(),
        retrieval_results=_sample_retrieval(),
        prompt="Sources: ...\nQuestion: what?",
        prompt_tokens=42,
        completion_tokens=24,
        answer="the answer",
    )
    assert isinstance(trace, Trace)
    assert trace.id > 0
    assert trace.dataset_id == 1
    assert trace.stages == _sample_stages()
    assert trace.retrieval_results == _sample_retrieval()
    assert trace.prompt_tokens == 42
    assert trace.completion_tokens == 24
    assert trace.answer == "the answer"
    assert trace.created_at > 0


def test_get_trace_returns_the_saved_row(conn):
    saved = save_trace(
        conn,
        dataset_id=1,
        stages=_sample_stages(),
        retrieval_results=_sample_retrieval(),
        prompt="p",
        prompt_tokens=1,
        completion_tokens=2,
        answer="a",
    )
    got = get_trace(conn, saved.id)
    assert got == saved


def test_get_trace_raises_when_missing(conn):
    with pytest.raises(TraceNotFoundError):
        get_trace(conn, 9999)


def test_save_trace_persists_cost_and_prices_as_of(conn):
    """Slice 08: ``cost_usd`` + ``prices_as_of`` round-trip via save/get."""
    saved = save_trace(
        conn,
        dataset_id=1,
        stages=_sample_stages(),
        retrieval_results=_sample_retrieval(),
        prompt="p",
        prompt_tokens=1,
        completion_tokens=2,
        answer="a",
        cost_usd=0.0123,
        prices_as_of="2026-05-01",
    )
    got = get_trace(conn, saved.id)
    assert got.cost_usd == pytest.approx(0.0123)
    assert got.prices_as_of == "2026-05-01"
