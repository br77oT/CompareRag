"""CRUD service for :class:`Dataset` rows.

Pure, connection-injected functions so they're trivially unit-testable
against an in-memory SQLite. The FastAPI router is a thin wrapper.
"""

from __future__ import annotations

import sqlite3
import time

from benchrag.datasets.models import Dataset


class DatasetNotFoundError(LookupError):
    """Raised when no Dataset row matches the given id."""


class DuplicateDatasetNameError(ValueError):
    """Raised when create_dataset is called with a name that already exists."""


class EmbedderMismatchError(ValueError):
    """Raised when a second ingest tries to switch the dataset's embedder.

    A dataset is pinned to one embedder by its first successful ingest so
    that query-time embedding matches ingest-time. Slice 07 will lift this
    restriction via content-addressed IngestionRuns.
    """


def create_dataset(conn: sqlite3.Connection, *, name: str, corpus_path: str) -> Dataset:
    name = name.strip()
    corpus_path = corpus_path.strip()
    if not name:
        raise ValueError("name must not be empty")
    if not corpus_path:
        raise ValueError("corpus_path must not be empty")

    now = time.time()
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO datasets(name, corpus_path, created_at) VALUES (?, ?, ?)",
                (name, corpus_path, now),
            )
    except sqlite3.IntegrityError as exc:
        raise DuplicateDatasetNameError(f"dataset name already exists: {name}") from exc
    return Dataset(
        id=cur.lastrowid,
        name=name,
        corpus_path=corpus_path,
        created_at=now,
        embedder="",
    )


def list_datasets(conn: sqlite3.Connection) -> list[Dataset]:
    rows = conn.execute(
        "SELECT id, name, corpus_path, created_at, embedder FROM datasets ORDER BY id"
    ).fetchall()
    return [Dataset(**dict(r)) for r in rows]


def get_dataset(conn: sqlite3.Connection, dataset_id: int) -> Dataset:
    row = conn.execute(
        "SELECT id, name, corpus_path, created_at, embedder FROM datasets WHERE id = ?",
        (dataset_id,),
    ).fetchone()
    if row is None:
        raise DatasetNotFoundError(f"dataset {dataset_id} not found")
    return Dataset(**dict(row))


def delete_dataset(conn: sqlite3.Connection, dataset_id: int) -> None:
    with conn:
        cur = conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
    if cur.rowcount == 0:
        raise DatasetNotFoundError(f"dataset {dataset_id} not found")


def set_dataset_embedder(
    conn: sqlite3.Connection, dataset_id: int, embedder: str
) -> None:
    """Pin a dataset to ``embedder``. No-op when the value already matches.

    Raises :class:`EmbedderMismatchError` when the dataset already has a
    different non-empty embedder set. Slice 07 will replace this with the
    content-addressed IngestionRun model.
    """
    ds = get_dataset(conn, dataset_id)
    if ds.embedder and ds.embedder != embedder:
        raise EmbedderMismatchError(
            f"dataset {dataset_id} is already pinned to embedder {ds.embedder!r}; "
            f"refusing to re-ingest with {embedder!r}"
        )
    if ds.embedder == embedder:
        return
    with conn:
        conn.execute(
            "UPDATE datasets SET embedder = ? WHERE id = ?",
            (embedder, dataset_id),
        )


def collection_name_for(dataset_id: int) -> str:
    """Qdrant collection name for a dataset.

    Slice 02 maps a dataset 1:1 to a collection. Slice 07 generalises this to
    ``{dataset_id}__{ingest_config_hash}`` for content addressing across the
    (parser, chunker, embedder) tuple.
    """
    return f"dataset_{dataset_id}"
