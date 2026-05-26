"""Sweep planner + executor (slices 12 and 13).

A "sweep" is a cross-product of axis variants run against a dataset.
This package owns the planner (slice 12) and will own the executor +
SSE worker (slice 13). The planner is a pure-function module — no DB
writes, no network IO — so it can be unit-tested against fixture
inputs.
"""

from benchrag.sweep.planner import (
    CellEstimate,
    IngestionConfig,
    Plan,
    SweepPlanner,
    SweepSpec,
    TraceHistorySample,
)

__all__ = [
    "CellEstimate",
    "IngestionConfig",
    "Plan",
    "SweepPlanner",
    "SweepSpec",
    "TraceHistorySample",
]
