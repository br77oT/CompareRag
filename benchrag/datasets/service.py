"""CRUD service for :class:`Dataset` rows.

Pure, connection-injected functions so they're trivially unit-testable
against an in-memory SQLite. The FastAPI router is a thin wrapper.

Slice 07 (ADR 0002) moved the (parser, chunker, embedder) tuple out of
the dataset row and into ``ingestion_runs``. The ``datasets.embedder``
column is still read by old smoke fixtures but no longer load-bearing —
it stays as an empty default for back-compat with the slice-06 schema.
"""

from __future__ import annotations

import sqlite3
import time

from benchrag.datasets.models import Dataset


class DatasetNotFoundError(LookupError):
    """Raised when no Dataset row matches the given id."""


class DuplicateDatasetNameError(ValueError):
    """Raised when create_dataset is called with a name that already exists."""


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
