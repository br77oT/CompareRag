"""Tests for the Dataset CRUD service.

Per PRD §Testing Decisions, deterministic logic (CRUD + migration) is
unit-tested. Thin API wrappers and React pages get smoke tests at most.
"""

from __future__ import annotations

import sqlite3
import time

import pytest

from benchrag.datasets.service import (
    DatasetNotFoundError,
    DuplicateDatasetNameError,
    EmbedderMismatchError,
    create_dataset,
    delete_dataset,
    get_dataset,
    list_datasets,
    set_dataset_embedder,
)
from benchrag.store.db import migrate


@pytest.fixture
def conn() -> sqlite3.Connection:
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    migrate(c)
    yield c
    c.close()


def test_migrate_creates_datasets_table(conn: sqlite3.Connection) -> None:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='datasets'"
    ).fetchall()
    assert len(rows) == 1


def test_migrate_is_idempotent(conn: sqlite3.Connection) -> None:
    migrate(conn)
    migrate(conn)
    rows = conn.execute(
        "SELECT count(*) AS n FROM sqlite_master WHERE type='table' AND name='datasets'"
    ).fetchone()
    assert rows["n"] == 1


def test_create_dataset_returns_row_with_id_and_created_at(conn: sqlite3.Connection) -> None:
    ds = create_dataset(conn, name="my-corpus", corpus_path="/abs/path/to/corpus")
    assert ds.id > 0
    assert ds.name == "my-corpus"
    assert ds.corpus_path == "/abs/path/to/corpus"
    assert ds.created_at > 0
    assert ds.created_at <= time.time() + 1


def test_create_dataset_rejects_duplicate_name(conn: sqlite3.Connection) -> None:
    create_dataset(conn, name="dup", corpus_path="/a")
    with pytest.raises(DuplicateDatasetNameError):
        create_dataset(conn, name="dup", corpus_path="/b")


def test_create_dataset_rejects_empty_name(conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError):
        create_dataset(conn, name="", corpus_path="/a")
    with pytest.raises(ValueError):
        create_dataset(conn, name="   ", corpus_path="/a")


def test_create_dataset_rejects_empty_corpus_path(conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError):
        create_dataset(conn, name="ok", corpus_path="")


def test_list_datasets_returns_in_creation_order(conn: sqlite3.Connection) -> None:
    a = create_dataset(conn, name="a", corpus_path="/a")
    b = create_dataset(conn, name="b", corpus_path="/b")
    c = create_dataset(conn, name="c", corpus_path="/c")
    rows = list_datasets(conn)
    assert [d.id for d in rows] == [a.id, b.id, c.id]


def test_list_datasets_empty(conn: sqlite3.Connection) -> None:
    assert list_datasets(conn) == []


def test_get_dataset_returns_existing_row(conn: sqlite3.Connection) -> None:
    created = create_dataset(conn, name="ds", corpus_path="/p")
    fetched = get_dataset(conn, created.id)
    assert fetched == created


def test_get_dataset_raises_when_missing(conn: sqlite3.Connection) -> None:
    with pytest.raises(DatasetNotFoundError):
        get_dataset(conn, 999)


def test_delete_dataset_removes_row(conn: sqlite3.Connection) -> None:
    ds = create_dataset(conn, name="to-delete", corpus_path="/p")
    delete_dataset(conn, ds.id)
    assert list_datasets(conn) == []
    with pytest.raises(DatasetNotFoundError):
        get_dataset(conn, ds.id)


def test_delete_dataset_raises_when_missing(conn: sqlite3.Connection) -> None:
    with pytest.raises(DatasetNotFoundError):
        delete_dataset(conn, 12345)


def test_set_dataset_embedder_pins_value_on_first_call(conn: sqlite3.Connection) -> None:
    ds = create_dataset(conn, name="ds", corpus_path="/p")
    assert ds.embedder == ""
    set_dataset_embedder(conn, ds.id, "bge:BAAI/bge-small-en-v1.5")
    refreshed = get_dataset(conn, ds.id)
    assert refreshed.embedder == "bge:BAAI/bge-small-en-v1.5"


def test_set_dataset_embedder_is_idempotent_for_same_value(conn: sqlite3.Connection) -> None:
    ds = create_dataset(conn, name="ds", corpus_path="/p")
    set_dataset_embedder(conn, ds.id, "bge:BAAI/bge-small-en-v1.5")
    # Same call again is a no-op.
    set_dataset_embedder(conn, ds.id, "bge:BAAI/bge-small-en-v1.5")
    assert get_dataset(conn, ds.id).embedder == "bge:BAAI/bge-small-en-v1.5"


def test_set_dataset_embedder_rejects_change_to_different_embedder(
    conn: sqlite3.Connection,
) -> None:
    ds = create_dataset(conn, name="ds", corpus_path="/p")
    set_dataset_embedder(conn, ds.id, "bge:BAAI/bge-small-en-v1.5")
    with pytest.raises(EmbedderMismatchError):
        set_dataset_embedder(conn, ds.id, "openai:text-embedding-3-small")


def test_collection_name_is_stable_per_dataset_id(conn: sqlite3.Connection) -> None:
    from benchrag.datasets.service import collection_name_for

    a = create_dataset(conn, name="alpha", corpus_path="/a")
    b = create_dataset(conn, name="beta", corpus_path="/b")
    assert collection_name_for(a.id) != collection_name_for(b.id)
    # Same id always maps to the same collection name.
    assert collection_name_for(a.id) == collection_name_for(a.id)
