"""State-machine tests for :class:`SweepExecutor` (slice 13).

The executor's job is to:

- pull queued :class:`QueryCellRow` rows in cache-friendly order (group by
  generator so Ollama doesn't blow VRAM swapping models),
- drive each one through ``queued → running → done | failed | cancelled``,
- emit the lifecycle events the SSE endpoint streams to the React app,
- and bail cleanly when the operator clicks Cancel.

This file deliberately tests the executor against a *fake* cell runner —
no live LLM, no live vector store. The eval pipeline that actually runs
each cell is wired in on the API layer.
"""

from __future__ import annotations

import sqlite3
import time

import pytest

from benchrag.store import db as db_module
from benchrag.sweep.events import SweepEventBus
from benchrag.sweep.executor import (
    CellResult,
    SweepExecutor,
    order_cells_by_generator,
)
from benchrag.sweep.planner import (
    CellEstimate,
    IngestionConfig,
    Plan,
    SweepSpec,
)
from benchrag.sweep.service import (
    cancel_sweep,
    create_sweep_from_plan,
    get_sweep,
    list_query_cells,
    reap_running,
    update_cell_status,
    update_sweep_status,
)


@pytest.fixture
def db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    db_module.migrate(conn)
    yield conn
    conn.close()


def _make_dataset(conn, name="ds-exec") -> int:
    cur = conn.execute(
        "INSERT INTO datasets(name, corpus_path, created_at) VALUES (?, ?, ?)",
        (name, "/p", 0),
    )
    return cur.lastrowid


def _plan_with_generators(dataset_id: int, generators: list[str]) -> Plan:
    spec = SweepSpec(
        dataset_id=dataset_id,
        parsers=["docling"],
        chunkers=["structure:{}"],
        embedders=["bge:BAAI/bge-small-en-v1.5"],
        vector_stores=["local_qdrant"],
        retrievers=["dense"],
        generators=generators,
    )
    cells = [
        CellEstimate(
            parser="docling",
            chunker="structure:{}",
            embedder="bge:BAAI/bge-small-en-v1.5",
            vector_store="local_qdrant",
            retriever="dense",
            generator=g,
            content_hash="h",
            estimate_runtime_ms=100.0,
            estimate_cost_usd=0.0,
        )
        for g in generators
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
        estimate_runtime_ms=100.0 * len(generators),
        estimate_cost_usd=0.0,
    )


def _success_runner(qa_score: float = 0.75, latency: float = 12.0):
    def run(cell, *, emit_stage):
        emit_stage("retrieve", 4.0)
        emit_stage("generate", 8.0)
        return CellResult(
            qa_score=qa_score,
            connection_score=None,
            claim_score=None,
            total_latency_ms=latency,
            cost_usd=0.0,
            stage_timings_ms={"retrieve": 4.0, "generate": 8.0},
        )

    return run


# -- Pure helpers ----------------------------------------------------------


def test_order_cells_groups_same_generator_consecutively():
    # Build six cells with two interleaved generators; the planner emits
    # them in cross-product order (gen A, gen B, gen A, gen B, ...). The
    # executor should regroup them so each generator block runs as one
    # contiguous batch.
    cells = []
    for i, gen in enumerate(["A", "B", "A", "B", "A", "B"]):
        cells.append(_fake_cell(id=i + 1, generator=gen))
    ordered = order_cells_by_generator(cells)
    gens = [c.generator for c in ordered]
    # The two blocks must be adjacent — A's all together and B's all
    # together, in either order.
    flips = sum(1 for a, b in zip(gens, gens[1:]) if a != b)
    assert flips == 1, gens


def test_order_cells_is_stable_within_a_generator():
    cells = [
        _fake_cell(id=10, generator="A", retriever="dense"),
        _fake_cell(id=11, generator="A", retriever="bm25"),
        _fake_cell(id=12, generator="B", retriever="dense"),
    ]
    ordered = order_cells_by_generator(cells)
    assert [c.id for c in ordered if c.generator == "A"] == [10, 11]


# -- Service state mutations ----------------------------------------------


def test_update_cell_status_advances_through_running_to_done(db):
    ds_id = _make_dataset(db)
    sweep = create_sweep_from_plan(db, _plan_with_generators(ds_id, ["A"]))
    cell = list_query_cells(db, sweep.id)[0]

    update_cell_status(db, cell.id, "running")
    refreshed = list_query_cells(db, sweep.id)[0]
    assert refreshed.status == "running"
    assert refreshed.started_at is not None
    assert refreshed.completed_at is None

    update_cell_status(
        db,
        cell.id,
        "done",
        result_summary={"qa_score": 0.7, "total_latency_ms": 5.0, "cost_usd": 0.0},
    )
    refreshed = list_query_cells(db, sweep.id)[0]
    assert refreshed.status == "done"
    assert refreshed.completed_at is not None
    assert refreshed.result_summary == {
        "qa_score": 0.7,
        "total_latency_ms": 5.0,
        "cost_usd": 0.0,
    }


def test_update_cell_status_failed_persists_error(db):
    ds_id = _make_dataset(db)
    sweep = create_sweep_from_plan(db, _plan_with_generators(ds_id, ["A"]))
    cell = list_query_cells(db, sweep.id)[0]

    update_cell_status(db, cell.id, "running")
    update_cell_status(
        db,
        cell.id,
        "failed",
        error_class="ValueError",
        error_message="bad embedder id",
    )
    refreshed = list_query_cells(db, sweep.id)[0]
    assert refreshed.status == "failed"
    assert refreshed.error_class == "ValueError"
    assert refreshed.error_message == "bad embedder id"
    assert refreshed.completed_at is not None


def test_update_sweep_status_tracks_started_completed(db):
    ds_id = _make_dataset(db)
    sweep = create_sweep_from_plan(db, _plan_with_generators(ds_id, ["A"]))

    update_sweep_status(db, sweep.id, "running")
    refreshed = get_sweep(db, sweep.id)
    assert refreshed.status == "running"
    assert refreshed.started_at is not None
    assert refreshed.completed_at is None

    update_sweep_status(db, sweep.id, "done")
    refreshed = get_sweep(db, sweep.id)
    assert refreshed.status == "done"
    assert refreshed.completed_at is not None


def test_cancel_sweep_sets_status_to_cancelling(db):
    ds_id = _make_dataset(db)
    sweep = create_sweep_from_plan(db, _plan_with_generators(ds_id, ["A"]))
    cancel_sweep(db, sweep.id)
    refreshed = get_sweep(db, sweep.id)
    assert refreshed.status == "cancelling"


def test_reap_running_resets_cells_and_sweeps(db):
    """Cells / sweeps marked ``running`` were orphaned by a process crash —
    they have to come back as ``queued`` (cells) and ``queued`` (sweep) so
    the next ``POST /sweeps/:id/run`` picks up where it left off.
    """
    ds_id = _make_dataset(db)
    sweep = create_sweep_from_plan(db, _plan_with_generators(ds_id, ["A", "B"]))
    cells = list_query_cells(db, sweep.id)

    # Simulate a crash mid-run: sweep + first cell are 'running'.
    update_sweep_status(db, sweep.id, "running")
    update_cell_status(db, cells[0].id, "running")

    reap_running(db)

    refreshed_sweep = get_sweep(db, sweep.id)
    refreshed_cells = list_query_cells(db, sweep.id)
    assert refreshed_sweep.status == "queued"
    assert refreshed_cells[0].status == "queued"
    # The other cell stays queued the whole time.
    assert refreshed_cells[1].status == "queued"


def test_reap_running_finalizes_cancelling_sweeps(db):
    """A sweep stuck in ``cancelling`` at startup time has nothing to
    finish — flip it to ``cancelled`` so the UI doesn't show a stale
    spinner. Cells still in ``running`` under it go ``cancelled`` too
    (their work was abandoned mid-execution).
    """
    ds_id = _make_dataset(db)
    sweep = create_sweep_from_plan(db, _plan_with_generators(ds_id, ["A"]))
    cells = list_query_cells(db, sweep.id)

    update_sweep_status(db, sweep.id, "cancelling")
    update_cell_status(db, cells[0].id, "running")

    reap_running(db)

    refreshed_sweep = get_sweep(db, sweep.id)
    refreshed_cells = list_query_cells(db, sweep.id)
    assert refreshed_sweep.status == "cancelled"
    assert refreshed_cells[0].status == "cancelled"


# -- Event bus ------------------------------------------------------------


def test_event_bus_round_trip():
    bus = SweepEventBus()
    sub = bus.subscribe(sweep_id=42)
    bus.publish(sweep_id=42, event={"type": "cell_started", "cell_id": 1})
    bus.publish(sweep_id=42, event={"type": "cell_done", "cell_id": 1})
    received = sub.drain()
    assert len(received) == 2
    assert received[0]["type"] == "cell_started"
    assert received[1]["type"] == "cell_done"


def test_event_bus_isolates_sweeps():
    bus = SweepEventBus()
    sub_a = bus.subscribe(sweep_id=1)
    sub_b = bus.subscribe(sweep_id=2)
    bus.publish(sweep_id=1, event={"type": "cell_started"})
    bus.publish(sweep_id=2, event={"type": "cell_done"})

    a = sub_a.drain()
    b = sub_b.drain()
    assert [e["type"] for e in a] == ["cell_started"]
    assert [e["type"] for e in b] == ["cell_done"]


# -- Executor end-to-end ---------------------------------------------------


def test_executor_runs_cells_in_generator_grouped_order(db):
    """The interleaved (A, B, A, B) input must execute as (A, A, B, B)
    or (B, B, A, A) — adjacent same-generator cells share Ollama VRAM.
    """
    ds_id = _make_dataset(db)
    sweep = create_sweep_from_plan(
        db, _plan_with_generators(ds_id, ["A", "B", "A", "B"])
    )

    order: list[str] = []

    def runner(cell, *, emit_stage):
        order.append(cell.generator)
        return CellResult(
            qa_score=0.5,
            connection_score=None,
            claim_score=None,
            total_latency_ms=1.0,
            cost_usd=0.0,
            stage_timings_ms={},
        )

    bus = SweepEventBus()
    SweepExecutor(db, bus).run(sweep.id, runner)

    flips = sum(1 for a, b in zip(order, order[1:]) if a != b)
    assert flips == 1, order


def test_executor_marks_cells_done_and_writes_result_summary(db):
    ds_id = _make_dataset(db)
    sweep = create_sweep_from_plan(db, _plan_with_generators(ds_id, ["A"]))
    bus = SweepEventBus()

    SweepExecutor(db, bus).run(sweep.id, _success_runner(qa_score=0.6, latency=11.0))

    cells = list_query_cells(db, sweep.id)
    assert [c.status for c in cells] == ["done"]
    summary = cells[0].result_summary
    assert summary["qa_score"] == 0.6
    assert summary["total_latency_ms"] == 11.0


def test_executor_marks_sweep_done_when_all_cells_succeed(db):
    ds_id = _make_dataset(db)
    sweep = create_sweep_from_plan(db, _plan_with_generators(ds_id, ["A", "B"]))
    bus = SweepEventBus()

    SweepExecutor(db, bus).run(sweep.id, _success_runner())

    refreshed = get_sweep(db, sweep.id)
    assert refreshed.status == "done"


def test_executor_marks_failing_cell_as_failed_and_continues(db):
    """A bad approach (e.g. a missing API key) shouldn't take down the
    rest of the sweep — record the failure on that cell and march on.
    """
    ds_id = _make_dataset(db)
    sweep = create_sweep_from_plan(db, _plan_with_generators(ds_id, ["A", "B"]))
    bus = SweepEventBus()

    seen: list[str] = []

    def runner(cell, *, emit_stage):
        seen.append(cell.generator)
        if cell.generator == "A":
            raise ValueError("generator A is grumpy")
        return CellResult(
            qa_score=0.5,
            connection_score=None,
            claim_score=None,
            total_latency_ms=1.0,
            cost_usd=0.0,
            stage_timings_ms={},
        )

    SweepExecutor(db, bus).run(sweep.id, runner)

    cells = sorted(list_query_cells(db, sweep.id), key=lambda c: c.id)
    by_gen = {c.generator: c for c in cells}
    assert by_gen["A"].status == "failed"
    assert by_gen["A"].error_class == "ValueError"
    assert "grumpy" in by_gen["A"].error_message
    assert by_gen["B"].status == "done"
    # Sweep finishes (with mixed cells); status should be 'done' since
    # cells were attempted to completion — failures don't abort the
    # whole sweep.
    assert get_sweep(db, sweep.id).status == "done"


def test_executor_emits_cell_lifecycle_events(db):
    ds_id = _make_dataset(db)
    sweep = create_sweep_from_plan(db, _plan_with_generators(ds_id, ["A"]))
    bus = SweepEventBus()
    sub = bus.subscribe(sweep_id=sweep.id)

    SweepExecutor(db, bus).run(sweep.id, _success_runner())

    events = sub.drain()
    types = [e["type"] for e in events]
    assert "cell_started" in types
    assert "stage_completed" in types
    assert "cell_done" in types
    assert "sweep_done" in types
    sweep_done = next(e for e in events if e["type"] == "sweep_done")
    assert sweep_done["succeeded"] == 1
    assert sweep_done["failed"] == 0
    assert sweep_done["total_cells"] == 1


def test_executor_emits_cell_failed_event(db):
    ds_id = _make_dataset(db)
    sweep = create_sweep_from_plan(db, _plan_with_generators(ds_id, ["A"]))
    bus = SweepEventBus()
    sub = bus.subscribe(sweep_id=sweep.id)

    def runner(cell, *, emit_stage):
        raise RuntimeError("oh no")

    SweepExecutor(db, bus).run(sweep.id, runner)

    events = sub.drain()
    failed = [e for e in events if e["type"] == "cell_failed"]
    assert len(failed) == 1
    assert failed[0]["error_class"] == "RuntimeError"
    assert "oh no" in failed[0]["error_message"]


def test_executor_honors_cancellation_between_cells(db):
    """Operator clicks Cancel mid-sweep — the *current* cell finishes
    (atomic-ish; we don't kill it) but every remaining queued cell flips
    to ``cancelled`` and the sweep ends as ``cancelled`` (not ``done``).
    """
    ds_id = _make_dataset(db)
    sweep = create_sweep_from_plan(
        db, _plan_with_generators(ds_id, ["A", "B", "C"])
    )
    bus = SweepEventBus()

    runs = 0

    def runner(cell, *, emit_stage):
        nonlocal runs
        runs += 1
        if runs == 1:
            # Sneak in a cancel request after the first cell starts.
            cancel_sweep(db, sweep.id)
        return CellResult(
            qa_score=0.5,
            connection_score=None,
            claim_score=None,
            total_latency_ms=1.0,
            cost_usd=0.0,
            stage_timings_ms={},
        )

    SweepExecutor(db, bus).run(sweep.id, runner)

    # The cancel happened before the loop re-entered the queue, so the
    # second + third cells never ran.
    assert runs == 1
    cells = sorted(list_query_cells(db, sweep.id), key=lambda c: c.id)
    statuses = [c.status for c in cells]
    assert statuses[0] == "done"
    assert statuses.count("cancelled") == 2
    assert get_sweep(db, sweep.id).status == "cancelled"


def test_executor_short_circuits_when_already_cancelling(db):
    """``POST /sweeps/:id/run`` on a sweep whose status is already
    ``cancelling`` should not do anything destructive — it should bail
    immediately and reap the sweep to ``cancelled``.
    """
    ds_id = _make_dataset(db)
    sweep = create_sweep_from_plan(db, _plan_with_generators(ds_id, ["A"]))
    cancel_sweep(db, sweep.id)
    bus = SweepEventBus()

    invoked = 0

    def runner(cell, *, emit_stage):
        nonlocal invoked
        invoked += 1
        return CellResult(0.5, None, None, 1.0, 0.0, {})

    SweepExecutor(db, bus).run(sweep.id, runner)

    assert invoked == 0
    assert get_sweep(db, sweep.id).status == "cancelled"


# -- Helpers ---------------------------------------------------------------


def _fake_cell(*, id: int, generator: str, retriever: str = "dense"):
    """Build a QueryCellRow without going through the DB.

    The order helper is a pure function; this lets us test it without
    standing up the sqlite schema.
    """
    from benchrag.sweep.service import QueryCellRow

    return QueryCellRow(
        id=id,
        sweep_id=1,
        parser="docling",
        chunker="structure:{}",
        embedder="bge:BAAI/bge-small-en-v1.5",
        vector_store="local_qdrant",
        retriever=retriever,
        generator=generator,
        content_hash="h",
        status="queued",
        created_at=time.time(),
        started_at=None,
        completed_at=None,
        error_class=None,
        error_message=None,
        result_summary=None,
    )
