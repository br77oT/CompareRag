"""Tests for the slice-12 SweepPlanner.

The planner is pure-function: takes a SweepSpec + a snapshot of
existing IngestionRuns and prior Trace rows, returns a Plan with the
cross-product enumerated, ingestion configs deduplicated, and runtime
+ cost estimates derived from history. No DB writes here — slice 13's
executor + the API layer are where state mutations live.
"""

from __future__ import annotations

from benchrag.sweep.planner import (
    CellEstimate,
    IngestionConfig,
    Plan,
    SweepPlanner,
    SweepSpec,
    TraceHistorySample,
)


def _spec(**overrides) -> SweepSpec:
    base = dict(
        dataset_id=1,
        parsers=["docling"],
        chunkers=["structure:{}"],
        embedders=["bge:BAAI/bge-small-en-v1.5"],
        vector_stores=["local_qdrant"],
        retrievers=["dense"],
        generators=["ollama:qwen2.5:7b-instruct"],
    )
    base.update(overrides)
    return SweepSpec(**base)


def test_plan_cross_product_count_is_product_of_axes():
    """Cells = |parsers| × |chunkers| × |embedders| × |vstore| × |retrievers| × |gens|."""
    plan = SweepPlanner().plan(
        _spec(
            retrievers=["dense", "bm25"],
            generators=["ollama:a", "ollama:b", "openai:gpt-4o-mini"],
        ),
        existing_ingestions=[],
        history=[],
    )
    assert plan.total_cells == 6
    assert len(plan.cells) == 6


def test_plan_deduplicates_ingestion_configs_across_cells():
    """Two retrievers × one ingest tuple == one IngestionConfig, two cells."""
    plan = SweepPlanner().plan(
        _spec(retrievers=["dense", "hybrid"]),
        existing_ingestions=[],
        history=[],
    )
    assert plan.total_cells == 2
    assert len(plan.unique_ingestions) == 1
    assert plan.unique_ingestions[0].parser == "docling"
    assert plan.unique_ingestions[0].chunker == "structure:{}"


def test_plan_counts_cached_vs_new_ingestions():
    """An ingestion tuple matching a done IngestionRun is cached."""
    existing = [
        IngestionConfig(
            parser="docling",
            chunker="structure:{}",
            embedder="bge:BAAI/bge-small-en-v1.5",
            vector_store="local_qdrant",
        )
    ]
    plan = SweepPlanner().plan(
        _spec(
            chunkers=["structure:{}", "structure:{\"target_tokens\":256}"],
        ),
        existing_ingestions=existing,
        history=[],
    )
    assert plan.unique_ingestions_count == 2
    assert plan.cached_ingestions_count == 1
    assert plan.new_ingestions_count == 1


def test_plan_marks_each_unique_ingestion_with_cached_flag():
    cfg = IngestionConfig(
        parser="docling",
        chunker="structure:{}",
        embedder="bge:BAAI/bge-small-en-v1.5",
        vector_store="local_qdrant",
    )
    plan = SweepPlanner().plan(
        _spec(),
        existing_ingestions=[cfg],
        history=[],
    )
    assert plan.unique_ingestions[0].cached is True


def test_plan_runtime_estimate_uses_calibration_when_no_history():
    """No prior Traces -> calibration probe value is applied per cell."""
    plan = SweepPlanner().plan(
        _spec(retrievers=["dense", "bm25"]),
        existing_ingestions=[],
        history=[],
        calibration_runtime_ms=500.0,
    )
    # 2 cells × 500ms = 1000ms baseline (plus per-new-ingestion ms below).
    assert plan.estimate_runtime_ms >= 1000.0


def test_plan_runtime_estimate_uses_prior_trace_data_when_present():
    """Median of matching Traces drives the per-cell runtime estimate."""
    history = [
        TraceHistorySample(
            generator="ollama:qwen2.5:7b-instruct", duration_ms=200.0, cost_usd=0.0
        ),
        TraceHistorySample(
            generator="ollama:qwen2.5:7b-instruct", duration_ms=400.0, cost_usd=0.0
        ),
        TraceHistorySample(
            generator="ollama:qwen2.5:7b-instruct", duration_ms=300.0, cost_usd=0.0
        ),
    ]
    plan = SweepPlanner().plan(
        _spec(),
        existing_ingestions=[],
        history=history,
        calibration_runtime_ms=999.0,
    )
    # Calibration is ignored once we have matching history; median = 300ms.
    cell = plan.cells[0]
    assert cell.estimate_runtime_ms == 300.0


def test_plan_cost_estimate_sums_per_cell_cost_estimates():
    history = [
        TraceHistorySample(
            generator="openai:gpt-4o-mini", duration_ms=100.0, cost_usd=0.01
        ),
        TraceHistorySample(
            generator="openai:gpt-4o-mini", duration_ms=100.0, cost_usd=0.03
        ),
    ]
    plan = SweepPlanner().plan(
        _spec(generators=["openai:gpt-4o-mini"]),
        existing_ingestions=[],
        history=history,
    )
    # Median cost = 0.02 per cell; 1 cell -> total 0.02.
    assert plan.estimate_cost_usd == 0.02


def test_plan_zero_cost_for_local_only_pipeline():
    history = [
        TraceHistorySample(
            generator="ollama:qwen2.5:7b-instruct", duration_ms=100.0, cost_usd=0.0
        ),
    ]
    plan = SweepPlanner().plan(
        _spec(),
        existing_ingestions=[],
        history=history,
    )
    assert plan.estimate_cost_usd == 0.0


def test_plan_runtime_includes_new_ingestion_estimate():
    """A new ingestion tuple adds its own runtime estimate on top of cells."""
    plan_new = SweepPlanner().plan(
        _spec(),
        existing_ingestions=[],
        history=[],
        calibration_runtime_ms=100.0,
        ingestion_runtime_ms=2000.0,
    )
    plan_cached = SweepPlanner().plan(
        _spec(),
        existing_ingestions=[
            IngestionConfig(
                parser="docling",
                chunker="structure:{}",
                embedder="bge:BAAI/bge-small-en-v1.5",
                vector_store="local_qdrant",
            )
        ],
        history=[],
        calibration_runtime_ms=100.0,
        ingestion_runtime_ms=2000.0,
    )
    # The cached plan should be lighter by exactly the new-ingestion cost.
    assert plan_new.estimate_runtime_ms - plan_cached.estimate_runtime_ms == 2000.0


def test_plan_axis_breakdown_counts_cells_per_axis_value():
    """The breakdown shows how many cells each axis value contributes."""
    plan = SweepPlanner().plan(
        _spec(
            retrievers=["dense", "bm25"],
            generators=["ollama:a", "ollama:b"],
        ),
        existing_ingestions=[],
        history=[],
    )
    # 2 × 2 = 4 cells; each retriever appears 2x, each generator 2x.
    assert plan.axis_breakdown["retrievers"]["dense"] == 2
    assert plan.axis_breakdown["retrievers"]["bm25"] == 2
    assert plan.axis_breakdown["generators"]["ollama:a"] == 2
    assert plan.axis_breakdown["generators"]["ollama:b"] == 2


def test_plan_empty_axis_yields_no_cells():
    """An axis with no selections collapses the cross-product to zero."""
    plan = SweepPlanner().plan(
        _spec(retrievers=[]),
        existing_ingestions=[],
        history=[],
    )
    assert plan.total_cells == 0
    assert plan.cells == []


def test_each_cell_has_content_hash_matching_ingestion_config():
    """Cell.content_hash links back to the IngestionConfig.content_hash."""
    plan = SweepPlanner().plan(
        _spec(retrievers=["dense", "bm25"]),
        existing_ingestions=[],
        history=[],
    )
    ingest_hash = plan.unique_ingestions[0].content_hash
    for cell in plan.cells:
        assert cell.content_hash == ingest_hash


def test_plan_returns_plan_type():
    plan = SweepPlanner().plan(_spec(), existing_ingestions=[], history=[])
    assert isinstance(plan, Plan)
    assert all(isinstance(c, CellEstimate) for c in plan.cells)
