"""Sweep execution state machine (slice 13).

:class:`SweepExecutor` drains the queued :class:`QueryCellRow` rows for
one sweep, marshalling each through ``queued → running → done | failed
| cancelled`` and emitting lifecycle events into the shared
:class:`SweepEventBus`. The actual per-cell work is pluggable: the
caller passes a :class:`CellRunner` (a callable). Tests use a fake
runner so the state machine can be exercised without a live retriever
or generator; the API layer hands in a real runner that drives the
ingestion + eval pipeline.

Cell ordering: :func:`order_cells_by_generator` groups same-generator
cells consecutively. The PRD's "worker model" goal is to maximise
Ollama VRAM cache hits — once Qwen 7B is loaded for one cell, the next
cell using the same model can reuse it; switching generators between
every cell would otherwise thrash the VRAM. We don't (yet) try to
interleave cloud generators with local ones over asyncio; that's a
performance optimisation for a future slice and the cross-product
loop here stays serial.

The executor checks the sweep's *current* status from SQLite between
cells so that ``POST /sweeps/:id/cancel`` (which only flips the row)
can intervene mid-execution without needing a shared in-memory token.
Once cancellation is observed, every queued cell flips to ``cancelled``
and the sweep is finalised as ``cancelled`` (not ``done``).
"""

from __future__ import annotations

import sqlite3
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Protocol

from benchrag.sweep.events import SweepEventBus
from benchrag.sweep.service import (
    QueryCellRow,
    get_sweep,
    list_query_cells,
    update_cell_status,
    update_sweep_status,
)


class SweepCancelled(Exception):
    """Sentinel raised internally when the executor sees a cancel flag."""


@dataclass(frozen=True)
class CellResult:
    """One cell's worth of results, the SSE-shaped summary.

    ``connection_score`` / ``claim_score`` are :data:`None` until slice
    14 lands the corresponding metrics; the Sweep Run page treats them
    as "n/a".
    """

    qa_score: float
    connection_score: float | None
    claim_score: float | None
    total_latency_ms: float
    cost_usd: float
    stage_timings_ms: dict[str, float] = field(default_factory=dict)


class CellRunner(Protocol):
    """Pluggable per-cell executor.

    The runner is called once per cell; it should run the cell to
    completion (ingest + eval pipeline) and return a :class:`CellResult`.
    Stage events can be emitted live via the ``emit_stage`` callback so
    the SSE stream shows per-stage progress before the cell finishes.
    """

    def __call__(
        self,
        cell: QueryCellRow,
        *,
        emit_stage: Callable[[str, float], None],
    ) -> CellResult: ...


def order_cells_by_generator(cells: list[QueryCellRow]) -> list[QueryCellRow]:
    """Group cells sharing a generator so adjacent cells reuse VRAM.

    Stable: the relative order *within* a generator block is preserved
    (so retrievers stay in the operator's chosen sequence) and the
    *order between blocks* matches first appearance — this avoids
    surprising re-ordering when the operator only picks one generator.
    """
    # OrderedDict preserves the first-seen order of each generator.
    buckets: "OrderedDict[str, list[QueryCellRow]]" = OrderedDict()
    for cell in cells:
        buckets.setdefault(cell.generator, []).append(cell)
    out: list[QueryCellRow] = []
    for bucket in buckets.values():
        out.extend(bucket)
    return out


@dataclass
class _RunStats:
    succeeded: int = 0
    failed: int = 0
    cancelled: int = 0
    total_cost_usd: float = 0.0


class SweepExecutor:
    """Sweep state machine — owns the loop, not the work.

    Constructed per-sweep call. Doesn't keep its own connection — it
    accepts one and uses it for every mutation so tests can pass an
    in-memory connection without monkeypatching ``connect()``.
    """

    def __init__(
        self, conn: sqlite3.Connection, bus: SweepEventBus
    ) -> None:
        self._conn = conn
        self._bus = bus

    def run(self, sweep_id: int, runner: CellRunner) -> None:
        """Execute every queued cell in ``sweep_id``.

        Pre-conditions: the sweep exists and has at least one queued
        cell. If the sweep is already cancelling at entry, we don't
        touch any cell — we just finalise the sweep to ``cancelled``.
        If the sweep is already terminal (``done`` / ``cancelled``)
        we bail without changes.
        """
        sweep = get_sweep(self._conn, sweep_id)
        if sweep.status in {"done", "cancelled"}:
            return
        if sweep.status == "cancelling":
            self._finalise_cancelled(sweep_id)
            return

        update_sweep_status(self._conn, sweep_id, "running")
        started_at = time.time()
        stats = _RunStats()

        cells = list_query_cells(self._conn, sweep_id)
        queued = [c for c in cells if c.status == "queued"]
        ordered = order_cells_by_generator(queued)

        for cell in ordered:
            current = get_sweep(self._conn, sweep_id)
            if current.status == "cancelling":
                self._mark_remaining_cancelled(sweep_id, from_id=cell.id)
                stats.cancelled += self._count_cancelled_from(sweep_id)
                self._finalise(sweep_id, stats, started_at, cancelled=True)
                return

            self._run_one_cell(cell, runner, stats)

        self._finalise(sweep_id, stats, started_at, cancelled=False)

    # -- internals --------------------------------------------------------

    def _run_one_cell(
        self, cell: QueryCellRow, runner: CellRunner, stats: _RunStats
    ) -> None:
        update_cell_status(self._conn, cell.id, "running")
        self._bus.publish(
            sweep_id=cell.sweep_id,
            event={
                "type": "cell_started",
                "cell_id": cell.id,
                "approach": {
                    "parser": cell.parser,
                    "chunker": cell.chunker,
                    "embedder": cell.embedder,
                    "vector_store": cell.vector_store,
                    "retriever": cell.retriever,
                    "generator": cell.generator,
                },
                "started_at": time.time(),
            },
        )

        def emit_stage(name: str, duration_ms: float) -> None:
            self._bus.publish(
                sweep_id=cell.sweep_id,
                event={
                    "type": "stage_completed",
                    "cell_id": cell.id,
                    "stage_name": name,
                    "duration_ms": duration_ms,
                    "completed_at": time.time(),
                },
            )

        try:
            result = runner(cell, emit_stage=emit_stage)
        except Exception as exc:  # noqa: BLE001 — surface as cell failure
            err_class = type(exc).__name__
            err_msg = str(exc)
            update_cell_status(
                self._conn,
                cell.id,
                "failed",
                error_class=err_class,
                error_message=err_msg,
            )
            self._bus.publish(
                sweep_id=cell.sweep_id,
                event={
                    "type": "cell_failed",
                    "cell_id": cell.id,
                    "error_class": err_class,
                    "error_message": err_msg,
                    "completed_at": time.time(),
                },
            )
            stats.failed += 1
            return

        summary = {
            "qa_score": result.qa_score,
            "connection_score": result.connection_score,
            "claim_score": result.claim_score,
            "total_latency_ms": result.total_latency_ms,
            "cost_usd": result.cost_usd,
        }
        update_cell_status(
            self._conn, cell.id, "done", result_summary=summary
        )
        self._bus.publish(
            sweep_id=cell.sweep_id,
            event={
                "type": "cell_done",
                "cell_id": cell.id,
                "result_summary": summary,
                "completed_at": time.time(),
            },
        )
        stats.succeeded += 1
        stats.total_cost_usd += result.cost_usd

    def _mark_remaining_cancelled(self, sweep_id: int, *, from_id: int) -> None:
        """Flip every still-queued cell (from ``from_id`` onward) to
        ``cancelled``.

        Called when the executor observes a cancel flag *between* cells
        — anything queued behind the current one is abandoned.
        """
        with self._conn:
            self._conn.execute(
                """
                UPDATE query_cells
                   SET status = 'cancelled',
                       completed_at = ?
                 WHERE sweep_id = ?
                   AND status = 'queued'
                """,
                (time.time(), sweep_id),
            )

    def _count_cancelled_from(self, sweep_id: int) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM query_cells WHERE sweep_id = ? AND status = 'cancelled'",
            (sweep_id,),
        ).fetchone()
        return int(row["n"] or 0)

    def _finalise_cancelled(self, sweep_id: int) -> None:
        """Already-cancelling sweep with no in-flight work: close it
        out as ``cancelled`` and mark queued cells too.
        """
        self._mark_remaining_cancelled(sweep_id, from_id=0)
        update_sweep_status(self._conn, sweep_id, "cancelled")
        self._bus.publish(
            sweep_id=sweep_id,
            event={
                "type": "sweep_done",
                "sweep_id": sweep_id,
                "total_cells": 0,
                "succeeded": 0,
                "failed": 0,
                "cancelled": self._count_cancelled_from(sweep_id),
                "total_runtime_ms": 0.0,
                "total_cost_usd": 0.0,
                "completed_at": time.time(),
            },
        )

    def _finalise(
        self,
        sweep_id: int,
        stats: _RunStats,
        started_at: float,
        *,
        cancelled: bool,
    ) -> None:
        final_status = "cancelled" if cancelled else "done"
        update_sweep_status(self._conn, sweep_id, final_status)
        total_cells = stats.succeeded + stats.failed + stats.cancelled
        self._bus.publish(
            sweep_id=sweep_id,
            event={
                "type": "sweep_done",
                "sweep_id": sweep_id,
                "total_cells": total_cells,
                "succeeded": stats.succeeded,
                "failed": stats.failed,
                "cancelled": stats.cancelled,
                "total_runtime_ms": (time.time() - started_at) * 1000.0,
                "total_cost_usd": stats.total_cost_usd,
                "completed_at": time.time(),
            },
        )
