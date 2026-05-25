"""IngestionRun: one row per ``(dataset, parser, chunker, embedder, vector_store)`` tuple.

Implements ADR 0002 (content-addressed collections). The
``content_hash`` is sha1 of
``"{parser}\\x1f{chunker_id}\\x1f{embedder_id}\\x1f{vector_store_id}"``
truncated to 16 hex chars; the collection name is
``dataset_{dataset_id}__{content_hash}`` so the same tuple ingested
twice reuses the same collection and the same SQLite row.

Slice 15 added ``vector_store_id`` to the tuple. The default value is
``"local_qdrant"`` so callers that haven't been updated yet keep
producing the same hashes for the pre-slice-15 tuples — existing rows
were backfilled with ``'local_qdrant'`` so they continue to dedup.

The table also stores per-stage timings (parse / chunk / embed) as a JSON
blob so the leaderboard can surface "p50 ingest" without a separate
metrics table. Slice 13's sweep executor writes the same shape.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time

from benchrag.ingestion.models import IngestionRun


class IngestionRunNotFoundError(LookupError):
    """Raised when no IngestionRun row matches the given id."""


def content_hash_for(
    *,
    parser: str,
    chunker_id: str,
    embedder_id: str,
    vector_store_id: str = "local_qdrant",
) -> str:
    """Hash the four ingestion-axis values into a stable hex digest.

    Uses ``\\x1f`` (ASCII Unit Separator) so values with embedded colons
    (chunker ids carry JSON; embedder ids carry slashes) can't collide
    across boundaries. Slice 15 added ``vector_store_id``; the default
    ``"local_qdrant"`` matches the pre-slice-15 hash so rows ingested
    before the migration still resolve.
    """
    raw = f"{parser}\x1f{chunker_id}\x1f{embedder_id}\x1f{vector_store_id}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def collection_name_for_config(
    *,
    dataset_id: int,
    parser: str,
    chunker_id: str,
    embedder_id: str,
    vector_store_id: str = "local_qdrant",
) -> str:
    """Logical collection name for a five-axis ingest tuple.

    See ADR 0002: collection names are not user-facing — the SQLite
    ``ingestion_runs`` table maps the hash back to its config when an
    operator needs to inspect. Each :class:`VectorStore` backend maps
    this logical name to its native identifier (Qdrant accepts as-is;
    Pinecone normalises underscores to dashes).
    """
    h = content_hash_for(
        parser=parser,
        chunker_id=chunker_id,
        embedder_id=embedder_id,
        vector_store_id=vector_store_id,
    )
    return f"dataset_{dataset_id}__{h}"


def start_ingestion_run(
    conn: sqlite3.Connection,
    *,
    dataset_id: int,
    parser: str,
    chunker_id: str,
    embedder_id: str,
    vector_store_id: str = "local_qdrant",
) -> IngestionRun:
    """Insert a new ``running`` IngestionRun row for the given tuple."""
    h = content_hash_for(
        parser=parser,
        chunker_id=chunker_id,
        embedder_id=embedder_id,
        vector_store_id=vector_store_id,
    )
    collection = collection_name_for_config(
        dataset_id=dataset_id,
        parser=parser,
        chunker_id=chunker_id,
        embedder_id=embedder_id,
        vector_store_id=vector_store_id,
    )
    now = time.time()
    with conn:
        cur = conn.execute(
            """
            INSERT INTO ingestion_runs(
                dataset_id, parser, chunker_id, embedder_id, vector_store_id,
                content_hash, collection_name, status,
                timings, chunks_ingested, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'running', '{}', 0, ?)
            """,
            (
                dataset_id,
                parser,
                chunker_id,
                embedder_id,
                vector_store_id,
                h,
                collection,
                now,
            ),
        )
    return IngestionRun(
        id=cur.lastrowid,
        dataset_id=dataset_id,
        parser=parser,
        chunker_id=chunker_id,
        embedder_id=embedder_id,
        vector_store_id=vector_store_id,
        content_hash=h,
        collection_name=collection,
        status="running",
        timings={},
        chunks_ingested=0,
        created_at=now,
    )


def complete_ingestion_run(
    conn: sqlite3.Connection,
    run_id: int,
    *,
    timings: dict[str, float],
    chunks_ingested: int,
) -> IngestionRun:
    """Mark a run done; record its per-stage timings + final chunk count."""
    blob = json.dumps(timings)
    with conn:
        cur = conn.execute(
            """
            UPDATE ingestion_runs
               SET status = 'done', timings = ?, chunks_ingested = ?
             WHERE id = ?
            """,
            (blob, chunks_ingested, run_id),
        )
    if cur.rowcount == 0:
        raise IngestionRunNotFoundError(f"ingestion run {run_id} not found")
    return _get(conn, run_id)


def find_done_run(
    conn: sqlite3.Connection,
    *,
    dataset_id: int,
    parser: str,
    chunker_id: str,
    embedder_id: str,
    vector_store_id: str = "local_qdrant",
) -> IngestionRun | None:
    """Return the matching ``done`` run for the tuple, or ``None``.

    Cache key is the content_hash, not the raw tuple — the hash is
    pre-computed at insert time so the lookup is a single indexed query.
    """
    h = content_hash_for(
        parser=parser,
        chunker_id=chunker_id,
        embedder_id=embedder_id,
        vector_store_id=vector_store_id,
    )
    row = conn.execute(
        """
        SELECT id, dataset_id, parser, chunker_id, embedder_id, vector_store_id,
               content_hash, collection_name, status, timings,
               chunks_ingested, created_at
          FROM ingestion_runs
         WHERE dataset_id = ? AND content_hash = ? AND status = 'done'
         ORDER BY id DESC
         LIMIT 1
        """,
        (dataset_id, h),
    ).fetchone()
    if row is None:
        return None
    return _row_to_model(row)


def list_runs_for_dataset(
    conn: sqlite3.Connection, dataset_id: int
) -> list[IngestionRun]:
    rows = conn.execute(
        """
        SELECT id, dataset_id, parser, chunker_id, embedder_id, vector_store_id,
               content_hash, collection_name, status, timings,
               chunks_ingested, created_at
          FROM ingestion_runs
         WHERE dataset_id = ?
         ORDER BY id
        """,
        (dataset_id,),
    ).fetchall()
    return [_row_to_model(r) for r in rows]


def _get(conn: sqlite3.Connection, run_id: int) -> IngestionRun:
    row = conn.execute(
        """
        SELECT id, dataset_id, parser, chunker_id, embedder_id, vector_store_id,
               content_hash, collection_name, status, timings,
               chunks_ingested, created_at
          FROM ingestion_runs
         WHERE id = ?
        """,
        (run_id,),
    ).fetchone()
    if row is None:
        raise IngestionRunNotFoundError(f"ingestion run {run_id} not found")
    return _row_to_model(row)


def _row_to_model(row: sqlite3.Row) -> IngestionRun:
    return IngestionRun(
        id=row["id"],
        dataset_id=row["dataset_id"],
        parser=row["parser"],
        chunker_id=row["chunker_id"],
        embedder_id=row["embedder_id"],
        vector_store_id=row["vector_store_id"],
        content_hash=row["content_hash"],
        collection_name=row["collection_name"],
        status=row["status"],
        timings=json.loads(row["timings"] or "{}"),
        chunks_ingested=row["chunks_ingested"],
        created_at=row["created_at"],
    )
