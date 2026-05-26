"""SQLite persistence for :class:`Sweep` + :class:`QueryCell` rows.

The planner stays pure (no DB); this module mediates between
:class:`benchrag.sweep.planner.Plan` and the ``sweeps`` /
``query_cells`` tables introduced by migrations ``0012`` + ``0013``.

Cells are persisted in ``queued`` state and rendered onto the Sweep
Run page in slice 13, where the executor advances them through
``running → done | failed | cancelled``.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass

from benchrag.sweep.planner import Plan

CellStatus = str  # 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
SweepStatus = str  # 'queued' | 'running' | 'done' | 'cancelling' | 'cancelled'


class SweepNotFoundError(LookupError):
    """Raised when ``get_sweep`` can't find a matching row."""


@dataclass(frozen=True)
class SweepRow:
    """One persisted sweep row.

    ``axes`` is the JSON-decoded :class:`SweepSpec` axis lists; the
    Sweep Run page renders these as the operator's original selection
    even after individual cells have been ticked off.
    """

    id: int
    dataset_id: int
    axes: dict[str, list[str]]
    status: SweepStatus
    estimate_runtime_ms: float
    estimate_cost_usd: float
    created_at: float


@dataclass(frozen=True)
class QueryCellRow:
    """One cell row inside a sweep."""

    id: int
    sweep_id: int
    parser: str
    chunker: str
    embedder: str
    vector_store: str
    retriever: str
    generator: str
    content_hash: str
    status: CellStatus
    created_at: float


def create_sweep_from_plan(conn: sqlite3.Connection, plan: Plan) -> SweepRow:
    """Insert a ``Sweep`` + one ``QueryCell`` per plan cell, all queued."""
    now = time.time()
    axes = {
        "parsers": plan.spec.parsers,
        "chunkers": plan.spec.chunkers,
        "embedders": plan.spec.embedders,
        "vector_stores": plan.spec.vector_stores,
        "retrievers": plan.spec.retrievers,
        "generators": plan.spec.generators,
    }
    with conn:
        cur = conn.execute(
            """
            INSERT INTO sweeps(
                dataset_id, axes, status,
                estimate_runtime_ms, estimate_cost_usd, created_at
            ) VALUES (?, ?, 'queued', ?, ?, ?)
            """,
            (
                plan.spec.dataset_id,
                json.dumps(axes),
                plan.estimate_runtime_ms,
                plan.estimate_cost_usd,
                now,
            ),
        )
        sweep_id = cur.lastrowid
        for cell in plan.cells:
            conn.execute(
                """
                INSERT INTO query_cells(
                    sweep_id, parser, chunker, embedder, vector_store,
                    retriever, generator, content_hash, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?)
                """,
                (
                    sweep_id,
                    cell.parser,
                    cell.chunker,
                    cell.embedder,
                    cell.vector_store,
                    cell.retriever,
                    cell.generator,
                    cell.content_hash,
                    now,
                ),
            )
    return get_sweep(conn, sweep_id)


def get_sweep(conn: sqlite3.Connection, sweep_id: int) -> SweepRow:
    row = conn.execute(
        """
        SELECT id, dataset_id, axes, status,
               estimate_runtime_ms, estimate_cost_usd, created_at
          FROM sweeps WHERE id = ?
        """,
        (sweep_id,),
    ).fetchone()
    if row is None:
        raise SweepNotFoundError(f"sweep {sweep_id} not found")
    return _row_to_sweep(row)


def list_sweeps(conn: sqlite3.Connection, dataset_id: int) -> list[SweepRow]:
    rows = conn.execute(
        """
        SELECT id, dataset_id, axes, status,
               estimate_runtime_ms, estimate_cost_usd, created_at
          FROM sweeps WHERE dataset_id = ?
          ORDER BY id
        """,
        (dataset_id,),
    ).fetchall()
    return [_row_to_sweep(r) for r in rows]


def list_query_cells(conn: sqlite3.Connection, sweep_id: int) -> list[QueryCellRow]:
    rows = conn.execute(
        """
        SELECT id, sweep_id, parser, chunker, embedder, vector_store,
               retriever, generator, content_hash, status, created_at
          FROM query_cells WHERE sweep_id = ?
          ORDER BY id
        """,
        (sweep_id,),
    ).fetchall()
    return [_row_to_cell(r) for r in rows]


def _row_to_sweep(row: sqlite3.Row) -> SweepRow:
    return SweepRow(
        id=row["id"],
        dataset_id=row["dataset_id"],
        axes=json.loads(row["axes"] or "{}"),
        status=row["status"],
        estimate_runtime_ms=row["estimate_runtime_ms"],
        estimate_cost_usd=row["estimate_cost_usd"],
        created_at=row["created_at"],
    )


def _row_to_cell(row: sqlite3.Row) -> QueryCellRow:
    return QueryCellRow(
        id=row["id"],
        sweep_id=row["sweep_id"],
        parser=row["parser"],
        chunker=row["chunker"],
        embedder=row["embedder"],
        vector_store=row["vector_store"],
        retriever=row["retriever"],
        generator=row["generator"],
        content_hash=row["content_hash"],
        status=row["status"],
        created_at=row["created_at"],
    )
