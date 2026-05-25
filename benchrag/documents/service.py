"""SQLite-backed registry mapping ``doc_id`` -> source PDF path.

Citation hovers (slice 16) call ``/pdf/{doc_id}/page/{n}/region`` rather
than passing raw absolute paths over the wire. This module owns that
mapping. The id is a sha1 of the *resolved* absolute path so the same
physical file via two lexical paths (``./x.pdf`` vs ``/abs/x.pdf``)
resolves to the same row.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from pathlib import Path


class DocumentNotFoundError(LookupError):
    """Raised when a doc_id has no registered source path."""


def doc_id_for_path(source_path: str) -> str:
    """Stable 16-hex-char id for a source PDF path.

    The input is normalised with :meth:`Path.resolve` (or falls back to
    :func:`os.path.normpath` when the file doesn't exist on disk) so
    callers don't have to agree on a canonical form before hashing.
    """
    p = Path(source_path)
    try:
        canonical = str(p.resolve(strict=False))
    except OSError:
        canonical = str(p)
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:16]


def register_document(conn: sqlite3.Connection, source_path: str) -> str:
    """Insert a ``documents`` row for ``source_path`` and return its doc_id.

    Idempotent — a second call for the same path is a no-op. We store
    the *resolved* path so downstream PDF rendering can find the file
    even if the caller passed a relative or symlinked location at
    ingest time.
    """
    canonical = str(Path(source_path).resolve(strict=False))
    doc_id = doc_id_for_path(source_path)
    with conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO documents(doc_id, source_path, created_at)
            VALUES (?, ?, ?)
            """,
            (doc_id, canonical, time.time()),
        )
    return doc_id


def get_document_path(conn: sqlite3.Connection, doc_id: str) -> str | None:
    """Return the registered source path for ``doc_id`` or ``None``."""
    row = conn.execute(
        "SELECT source_path FROM documents WHERE doc_id = ?", (doc_id,)
    ).fetchone()
    return None if row is None else row["source_path"]
