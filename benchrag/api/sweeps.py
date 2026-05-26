"""Sweep API surface (slice 12).

Two endpoints today; slice 13 will add execution + SSE.

- ``POST /datasets/{id}/sweeps/plan`` — runs the planner against the
  dataset's existing IngestionRuns + Trace history and returns the
  :class:`Plan` *without* persisting anything. The React Sweep page
  renders this estimate before the operator confirms.
- ``POST /datasets/{id}/sweeps`` — persists a :class:`SweepRow` plus
  one queued :class:`QueryCellRow` per plan cell. The response carries
  the new sweep id so the UI can navigate to the (future) Sweep Run
  page in slice 13.
- ``GET /datasets/{id}/sweeps`` / ``GET /sweeps/{id}/cells`` — round-
  trip getters consumed by the same UI.

This module is intentionally thin: all interesting logic lives in
:mod:`benchrag.sweep.planner` (pure functions) and
:mod:`benchrag.sweep.service` (SQLite I/O), where unit tests cover the
edge cases. The route handlers just shuffle bytes.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from benchrag.cost import compute_cost_usd, default_price_table
from benchrag.datasets.service import DatasetNotFoundError, get_dataset
from benchrag.embedding.base import parse_embedder_id
from benchrag.generation.base import parse_generator_id
from benchrag.ingestion.runs import list_runs_for_dataset
from benchrag.store.db import connect
from benchrag.sweep.planner import (
    IngestionConfig,
    Plan,
    SweepPlanner,
    SweepSpec,
    TraceHistorySample,
)
from benchrag.sweep.service import (
    SweepNotFoundError,
    create_sweep_from_plan,
    get_sweep,
    list_query_cells,
    list_sweeps,
)

router = APIRouter()


class SweepAxes(BaseModel):
    """Axis multi-selects from the React Sweep page."""

    parsers: list[str] = Field(default_factory=list)
    chunkers: list[str] = Field(default_factory=list)
    embedders: list[str] = Field(default_factory=list)
    vector_stores: list[str] = Field(default_factory=list)
    retrievers: list[str] = Field(default_factory=list)
    generators: list[str] = Field(default_factory=list)


class SweepPlanRequest(BaseModel):
    axes: SweepAxes


class IngestionConfigOut(BaseModel):
    parser: str
    chunker: str
    embedder: str
    vector_store: str
    content_hash: str
    cached: bool


class CellEstimateOut(BaseModel):
    parser: str
    chunker: str
    embedder: str
    vector_store: str
    retriever: str
    generator: str
    content_hash: str
    estimate_runtime_ms: float
    estimate_cost_usd: float


class PlanOut(BaseModel):
    total_cells: int
    unique_ingestions_count: int
    cached_ingestions_count: int
    new_ingestions_count: int
    estimate_runtime_ms: float
    estimate_cost_usd: float
    cells: list[CellEstimateOut]
    unique_ingestions: list[IngestionConfigOut]
    axis_breakdown: dict[str, dict[str, int]]
    axes: SweepAxes


class SweepOut(BaseModel):
    id: int
    dataset_id: int
    status: str
    estimate_runtime_ms: float
    estimate_cost_usd: float
    axes: SweepAxes
    created_at: float


class QueryCellOut(BaseModel):
    id: int
    sweep_id: int
    parser: str
    chunker: str
    embedder: str
    vector_store: str
    retriever: str
    generator: str
    content_hash: str
    status: str
    created_at: float


def _require_dataset(dataset_id: int):
    try:
        return get_dataset(connect(), dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _build_history(conn) -> list[TraceHistorySample]:
    """Pull a TraceHistorySample list out of the ``traces`` table.

    Sums the per-stage durations into a single ``duration_ms``;
    ``cost_usd`` is read straight off the row. Skips rows with an
    empty ``generator`` (legacy retrieve_compare traces) since they
    don't have a meaningful generator-keyed match.
    """
    import json as _json

    rows = conn.execute(
        "SELECT stages, generator, cost_usd FROM traces"
    ).fetchall()
    out: list[TraceHistorySample] = []
    for r in rows:
        gen = r["generator"]
        if not gen:
            continue
        try:
            stages = _json.loads(r["stages"] or "[]")
        except (ValueError, TypeError):
            stages = []
        duration = sum(float(s.get("duration_ms", 0)) for s in stages)
        out.append(
            TraceHistorySample(
                generator=gen, duration_ms=duration, cost_usd=float(r["cost_usd"] or 0)
            )
        )
    return out


def _existing_ingestion_configs(conn, dataset_id: int) -> list[IngestionConfig]:
    runs = list_runs_for_dataset(conn, dataset_id)
    return [
        IngestionConfig(
            parser=r.parser,
            chunker=r.chunker_id,
            embedder=r.embedder_id,
            vector_store=r.vector_store_id,
        )
        for r in runs
        if r.status == "done"
    ]


def _calibration_cost_estimate(generator: str) -> float:
    """Fallback cost estimate for cloud generators with no Trace history.

    Uses a 1500-token I/O budget (≈ ``retrieval_top_k=5`` chunks of
    prompt + a few hundred completion tokens) against the price table.
    Local generators always resolve to $0.
    """
    table = default_price_table()
    try:
        provider, model = parse_generator_id(generator)
    except ValueError:
        return 0.0
    return compute_cost_usd(
        table,
        provider=provider,
        model=model,
        input_tokens=1200,
        output_tokens=300,
    )


def _to_plan_out(plan: Plan) -> PlanOut:
    return PlanOut(
        total_cells=plan.total_cells,
        unique_ingestions_count=plan.unique_ingestions_count,
        cached_ingestions_count=plan.cached_ingestions_count,
        new_ingestions_count=plan.new_ingestions_count,
        estimate_runtime_ms=plan.estimate_runtime_ms,
        estimate_cost_usd=plan.estimate_cost_usd,
        cells=[
            CellEstimateOut(
                parser=c.parser,
                chunker=c.chunker,
                embedder=c.embedder,
                vector_store=c.vector_store,
                retriever=c.retriever,
                generator=c.generator,
                content_hash=c.content_hash,
                estimate_runtime_ms=c.estimate_runtime_ms,
                estimate_cost_usd=c.estimate_cost_usd,
            )
            for c in plan.cells
        ],
        unique_ingestions=[
            IngestionConfigOut(
                parser=i.parser,
                chunker=i.chunker,
                embedder=i.embedder,
                vector_store=i.vector_store,
                content_hash=i.content_hash,
                cached=i.cached,
            )
            for i in plan.unique_ingestions
        ],
        axis_breakdown=plan.axis_breakdown,
        axes=SweepAxes(
            parsers=plan.spec.parsers,
            chunkers=plan.spec.chunkers,
            embedders=plan.spec.embedders,
            vector_stores=plan.spec.vector_stores,
            retrievers=plan.spec.retrievers,
            generators=plan.spec.generators,
        ),
    )


def _to_sweep_out(row) -> SweepOut:
    axes = row.axes
    return SweepOut(
        id=row.id,
        dataset_id=row.dataset_id,
        status=row.status,
        estimate_runtime_ms=row.estimate_runtime_ms,
        estimate_cost_usd=row.estimate_cost_usd,
        axes=SweepAxes(
            parsers=axes.get("parsers", []),
            chunkers=axes.get("chunkers", []),
            embedders=axes.get("embedders", []),
            vector_stores=axes.get("vector_stores", []),
            retrievers=axes.get("retrievers", []),
            generators=axes.get("generators", []),
        ),
        created_at=row.created_at,
    )


def _build_plan(dataset_id: int, axes: SweepAxes) -> Plan:
    conn = connect()
    history = _build_history(conn)
    existing = _existing_ingestion_configs(conn, dataset_id)

    spec = SweepSpec(
        dataset_id=dataset_id,
        parsers=axes.parsers,
        chunkers=axes.chunkers,
        embedders=axes.embedders,
        vector_stores=axes.vector_stores,
        retrievers=axes.retrievers,
        generators=axes.generators,
    )
    plan = SweepPlanner().plan(
        spec, existing_ingestions=existing, history=history
    )
    # For cells whose generator has no history (calibration applied),
    # fold in a per-cell static-table cost estimate so the operator
    # sees a real "$" before running. The planner stays pure; this is
    # the API layer's responsibility to seed the static-table cost
    # when history would otherwise yield $0 for an unknown cloud cell.
    seen_history = {h.generator for h in history}
    extra_cost = 0.0
    for cell in plan.cells:
        if cell.generator in seen_history:
            continue
        cost = _calibration_cost_estimate(cell.generator)
        cell.estimate_cost_usd = cost
        extra_cost += cost
    # Also seed the embedder cost when it's a cloud embedder with no
    # history. Same 1500-token budget heuristic — query-embed input
    # tokens dominate, output tokens are always 0 for embedders.
    table = default_price_table()
    for cell in plan.cells:
        try:
            emb_provider, emb_model = parse_embedder_id(cell.embedder)
        except ValueError:
            continue
        emb_cost = compute_cost_usd(
            table,
            provider=emb_provider,
            model=emb_model,
            input_tokens=1200,
            output_tokens=0,
        )
        if emb_cost > 0:
            cell.estimate_cost_usd += emb_cost
            extra_cost += emb_cost
    plan.estimate_cost_usd += extra_cost
    return plan


@router.post("/datasets/{dataset_id}/sweeps/plan", response_model=PlanOut)
def plan_sweep(dataset_id: int, req: SweepPlanRequest) -> PlanOut:
    _require_dataset(dataset_id)
    plan = _build_plan(dataset_id, req.axes)
    return _to_plan_out(plan)


@router.post("/datasets/{dataset_id}/sweeps", response_model=SweepOut)
def create_sweep(dataset_id: int, req: SweepPlanRequest) -> SweepOut:
    _require_dataset(dataset_id)
    plan = _build_plan(dataset_id, req.axes)
    if plan.total_cells == 0:
        raise HTTPException(
            status_code=422, detail="sweep must include at least one cell"
        )
    sweep = create_sweep_from_plan(connect(), plan)
    return _to_sweep_out(sweep)


@router.get("/datasets/{dataset_id}/sweeps", response_model=list[SweepOut])
def list_sweeps_endpoint(dataset_id: int) -> list[SweepOut]:
    _require_dataset(dataset_id)
    return [_to_sweep_out(s) for s in list_sweeps(connect(), dataset_id)]


@router.get("/sweeps/{sweep_id}", response_model=SweepOut)
def get_sweep_endpoint(sweep_id: int) -> SweepOut:
    try:
        return _to_sweep_out(get_sweep(connect(), sweep_id))
    except SweepNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/sweeps/{sweep_id}/cells", response_model=list[QueryCellOut])
def list_cells_endpoint(sweep_id: int) -> list[QueryCellOut]:
    try:
        get_sweep(connect(), sweep_id)
    except SweepNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    cells = list_query_cells(connect(), sweep_id)
    return [
        QueryCellOut(
            id=c.id,
            sweep_id=c.sweep_id,
            parser=c.parser,
            chunker=c.chunker,
            embedder=c.embedder,
            vector_store=c.vector_store,
            retriever=c.retriever,
            generator=c.generator,
            content_hash=c.content_hash,
            status=c.status,
            created_at=c.created_at,
        )
        for c in cells
    ]
