"""SQLite persistence for :class:`Sweep` + :class:`QueryCell` rows.

The planner stays pure (no DB); this module mediates between
:class:`benchrag.sweep.planner.Plan` and the ``sweeps`` /
``query_cells`` tables introduced by migrations ``0012`` + ``0013``.

Slice 13 adds the mutating helpers the executor uses
(:func:`update_cell_status`, :func:`update_sweep_status`,
:func:`cancel_sweep`, :func:`reap_running`) plus per-row execution-state
columns (``started_at`` / ``completed_at`` / ``error_class`` /
``error_message`` / ``result_summary``) via migration ``0014``.

The state machine itself lives in :mod:`benchrag.sweep.executor`; this
module exposes the smallest possible primitives so it can be unit-tested
without an HTTP layer.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass

from benchrag.sweep.planner import Plan

CellStatus = str  # 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
SweepStatus = str  # 'queued' | 'running' | 'done' | 'cancelling' | 'cancelled'

_CELL_TERMINAL = {"done", "failed", "cancelled"}
_SWEEP_TERMINAL = {"done", "cancelled"}


class SweepNotFoundError(LookupError):
    """Raised when ``get_sweep`` can't find a matching row."""


@dataclass(frozen=True)
class SweepRow:
    """One persisted sweep row.

    ``axes`` is the JSON-decoded :class:`SweepSpec` axis lists; the
    Sweep Run page renders these as the operator's original selection
    even after individual cells have been ticked off.

    ``judge`` is the slice-22 optional override; ``None`` falls back
    to :data:`benchrag.api.evals.DEFAULT_JUDGE_ID` at cell-runner time.
    """

    id: int
    dataset_id: int
    axes: dict[str, list[str]]
    status: SweepStatus
    estimate_runtime_ms: float
    estimate_cost_usd: float
    created_at: float
    started_at: float | None = None
    completed_at: float | None = None
    judge: str | None = None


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
    started_at: float | None = None
    completed_at: float | None = None
    error_class: str | None = None
    error_message: str | None = None
    result_summary: dict | None = None


def create_sweep_from_plan(
    conn: sqlite3.Connection, plan: Plan, *, judge: str | None = None
) -> SweepRow:
    """Insert a ``Sweep`` + one ``QueryCell`` per plan cell, all queued.

    ``judge`` (slice 22) is persisted on the sweep row; the executor's
    cell runner forwards it into every ``EvalRunRequest``. ``None`` keeps
    today's behaviour (the eval endpoint falls back to its own default).
    """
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
                estimate_runtime_ms, estimate_cost_usd, created_at, judge
            ) VALUES (?, ?, 'queued', ?, ?, ?, ?)
            """,
            (
                plan.spec.dataset_id,
                json.dumps(axes),
                plan.estimate_runtime_ms,
                plan.estimate_cost_usd,
                now,
                judge,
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
               estimate_runtime_ms, estimate_cost_usd, created_at,
               started_at, completed_at, judge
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
               estimate_runtime_ms, estimate_cost_usd, created_at,
               started_at, completed_at, judge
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
               retriever, generator, content_hash, status, created_at,
               started_at, completed_at, error_class, error_message,
               result_summary
          FROM query_cells WHERE sweep_id = ?
          ORDER BY id
        """,
        (sweep_id,),
    ).fetchall()
    return [_row_to_cell(r) for r in rows]


def update_cell_status(
    conn: sqlite3.Connection,
    cell_id: int,
    status: CellStatus,
    *,
    error_class: str | None = None,
    error_message: str | None = None,
    result_summary: dict | None = None,
) -> None:
    """Advance one cell through the state machine.

    Side-effects:

    - First transition to ``running`` stamps ``started_at`` (subsequent
      transitions don't re-stamp — re-running a cell isn't a thing yet,
      but if it ever becomes one, the original start time is what the
      operator cares about).
    - Any terminal status (``done`` / ``failed`` / ``cancelled``)
      stamps ``completed_at``.
    - ``error_class`` / ``error_message`` are written only when status
      is ``failed``; ``result_summary`` only on ``done``.
    """
    now = time.time()
    fields = ["status = ?"]
    params: list = [status]

    if status == "running":
        fields.append(
            "started_at = COALESCE(started_at, ?)"
        )
        params.append(now)
    if status in _CELL_TERMINAL:
        fields.append("completed_at = ?")
        params.append(now)
    if status == "failed":
        fields.append("error_class = ?")
        fields.append("error_message = ?")
        params.append(error_class)
        params.append(error_message)
    if status == "done" and result_summary is not None:
        fields.append("result_summary = ?")
        params.append(json.dumps(result_summary))

    params.append(cell_id)
    with conn:
        conn.execute(
            f"UPDATE query_cells SET {', '.join(fields)} WHERE id = ?",
            params,
        )


def update_sweep_status(
    conn: sqlite3.Connection, sweep_id: int, status: SweepStatus
) -> None:
    """Advance one sweep through the state machine.

    Same start/complete stamping rules as :func:`update_cell_status`,
    but with ``done`` / ``cancelled`` as the only terminal states (a
    sweep never goes to ``failed`` — partial failures stay on the
    individual cells).
    """
    now = time.time()
    fields = ["status = ?"]
    params: list = [status]
    if status == "running":
        fields.append("started_at = COALESCE(started_at, ?)")
        params.append(now)
    if status in _SWEEP_TERMINAL:
        fields.append("completed_at = ?")
        params.append(now)
    params.append(sweep_id)
    with conn:
        conn.execute(
            f"UPDATE sweeps SET {', '.join(fields)} WHERE id = ?",
            params,
        )


def cancel_sweep(conn: sqlite3.Connection, sweep_id: int) -> None:
    """Set sweep status to ``cancelling``.

    The executor checks this flag before pulling the next cell — it
    can't kill a running cell mid-flight, but it will mark everything
    queued behind it as ``cancelled`` and finalise the sweep to
    ``cancelled`` once the in-flight one returns.

    No-op if the sweep is already terminal.
    """
    with conn:
        conn.execute(
            """
            UPDATE sweeps
               SET status = 'cancelling'
             WHERE id = ?
               AND status NOT IN ('done', 'cancelled')
            """,
            (sweep_id,),
        )


def reap_running(conn: sqlite3.Connection) -> None:
    """Recover from a crash: orphaned ``running`` rows must reset.

    Called once at FastAPI startup. The rules:

    - Any cell in ``running`` is set back to ``queued`` (the executor
      will re-pick it up on the next ``/run`` call). ``started_at`` is
      cleared so the next run gets a fresh timestamp.
    - Any sweep in ``running`` is set back to ``queued`` — its ``/run``
      call vanished with the process.
    - Any sweep in ``cancelling`` is finalised to ``cancelled``: it
      can't be cancelled mid-flight if there's no in-flight cell to
      finish, so we close it out. Cells in ``running`` under that
      sweep flip to ``cancelled`` to match.
    """
    with conn:
        # Cancelling sweeps: any running cells under them have been
        # abandoned, so they're now cancelled (not queued).
        conn.execute(
            """
            UPDATE query_cells
               SET status = 'cancelled',
                   completed_at = ?
             WHERE status = 'running'
               AND sweep_id IN (
                   SELECT id FROM sweeps WHERE status = 'cancelling'
               )
            """,
            (time.time(),),
        )
        # Other running cells: reset to queued for the next /run call.
        conn.execute(
            """
            UPDATE query_cells
               SET status = 'queued',
                   started_at = NULL
             WHERE status = 'running'
            """
        )
        # Cancelling sweeps -> cancelled.
        conn.execute(
            """
            UPDATE sweeps
               SET status = 'cancelled',
                   completed_at = ?
             WHERE status = 'cancelling'
            """,
            (time.time(),),
        )
        # Running sweeps -> queued.
        conn.execute(
            """
            UPDATE sweeps
               SET status = 'queued',
                   started_at = NULL
             WHERE status = 'running'
            """
        )


def _row_to_sweep(row: sqlite3.Row) -> SweepRow:
    return SweepRow(
        id=row["id"],
        dataset_id=row["dataset_id"],
        axes=json.loads(row["axes"] or "{}"),
        status=row["status"],
        estimate_runtime_ms=row["estimate_runtime_ms"],
        estimate_cost_usd=row["estimate_cost_usd"],
        created_at=row["created_at"],
        started_at=row["started_at"],
        completed_at=row["completed_at"],
        judge=row["judge"],
    )


def _row_to_cell(row: sqlite3.Row) -> QueryCellRow:
    raw_summary = row["result_summary"]
    summary: dict | None
    if raw_summary:
        try:
            summary = json.loads(raw_summary)
        except (ValueError, TypeError):
            summary = None
    else:
        summary = None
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
        started_at=row["started_at"],
        completed_at=row["completed_at"],
        error_class=row["error_class"],
        error_message=row["error_message"],
        result_summary=summary,
    )
