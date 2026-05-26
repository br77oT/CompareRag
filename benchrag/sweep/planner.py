"""Pure-function sweep planner (slice 12).

Given a :class:`SweepSpec` plus a snapshot of the dataset's existing
IngestionRuns and prior Trace history, :class:`SweepPlanner` returns a
:class:`Plan` describing:

- The enumerated cross-product of cells (``parser × chunker × embedder
  × vector_store × retriever × generator``).
- The deduplicated set of ingestion configs (one per
  ``(parser, chunker, embedder, vector_store)`` tuple), each flagged
  ``cached`` if a matching done :class:`IngestionRun` already exists.
- Per-cell runtime + cost estimates derived from history (median of
  matching Traces), falling back to a calibration probe when nothing
  matches.
- The full sweep's total runtime + cost estimate, where new
  ingestions contribute an extra runtime cost on top of the cells.

Decisions:

- **Median, not mean** for runtime/cost aggregates. The mean is too
  sensitive to a single warm-up outlier — a 10s cold-load of an
  Ollama model would dominate the estimate forever. Median is more
  representative of the steady-state.
- **Calibration is a single number**, not per-cell. The PRD calls for
  "a small calibration probe if none exist"; the planner doesn't
  actually run that probe — the API layer is responsible for kicking
  one off when ``history`` is empty. The planner just accepts a
  fallback runtime so it stays pure.
- **content_hash matches IngestionRun's hash function** so that "is
  this tuple cached?" is a string compare against existing run
  ``content_hash`` values, not a fresh tuple comparison.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from itertools import product

from benchrag.ingestion.runs import content_hash_for


@dataclass(frozen=True)
class SweepSpec:
    """The operator's axis selections for one sweep.

    Each axis is a list because the React UI multi-selects; the
    cross-product over all of them is the cell set.
    """

    dataset_id: int
    parsers: list[str]
    chunkers: list[str]
    embedders: list[str]
    vector_stores: list[str]
    retrievers: list[str]
    generators: list[str]


@dataclass(frozen=True)
class TraceHistorySample:
    """A historical Trace boiled down to "what did this approach cost?".

    ``duration_ms`` is the sum of per-stage durations on the Trace;
    ``cost_usd`` is the persisted total. Carries the ``generator`` so
    the planner can pick out matching rows for per-cell estimates.
    """

    generator: str
    duration_ms: float
    cost_usd: float


@dataclass
class IngestionConfig:
    """One unique ``(parser, chunker, embedder, vector_store)`` tuple."""

    parser: str
    chunker: str
    embedder: str
    vector_store: str
    cached: bool = False

    @property
    def content_hash(self) -> str:
        return content_hash_for(
            parser=self.parser,
            chunker_id=self.chunker,
            embedder_id=self.embedder,
            vector_store_id=self.vector_store,
        )


@dataclass
class CellEstimate:
    """One cell in the cross-product, with its per-cell estimates."""

    parser: str
    chunker: str
    embedder: str
    vector_store: str
    retriever: str
    generator: str
    content_hash: str
    estimate_runtime_ms: float
    estimate_cost_usd: float


@dataclass
class Plan:
    """The planner's output: cells, ingestions, totals."""

    spec: SweepSpec
    cells: list[CellEstimate]
    unique_ingestions: list[IngestionConfig]
    estimate_runtime_ms: float
    estimate_cost_usd: float
    axis_breakdown: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def total_cells(self) -> int:
        return len(self.cells)

    @property
    def unique_ingestions_count(self) -> int:
        return len(self.unique_ingestions)

    @property
    def cached_ingestions_count(self) -> int:
        return sum(1 for c in self.unique_ingestions if c.cached)

    @property
    def new_ingestions_count(self) -> int:
        return self.unique_ingestions_count - self.cached_ingestions_count


class SweepPlanner:
    """Computes a :class:`Plan` from a :class:`SweepSpec` and history."""

    def plan(
        self,
        spec: SweepSpec,
        *,
        existing_ingestions: list[IngestionConfig],
        history: list[TraceHistorySample],
        calibration_runtime_ms: float = 1000.0,
        ingestion_runtime_ms: float = 5000.0,
    ) -> Plan:
        cached_hashes = {c.content_hash for c in existing_ingestions}

        # Cross-product over ingestion axes first so we can compute the
        # set of unique ingestion configs in one pass.
        ingestion_tuples = list(
            product(
                spec.parsers, spec.chunkers, spec.embedders, spec.vector_stores
            )
        )
        unique_ingestions: list[IngestionConfig] = []
        seen_ingestion_hashes: set[str] = set()
        for parser, chunker, embedder, vs in ingestion_tuples:
            cfg = IngestionConfig(
                parser=parser,
                chunker=chunker,
                embedder=embedder,
                vector_store=vs,
            )
            if cfg.content_hash in seen_ingestion_hashes:
                continue
            cfg.cached = cfg.content_hash in cached_hashes
            unique_ingestions.append(cfg)
            seen_ingestion_hashes.add(cfg.content_hash)

        # Full cross-product over every axis -> cells.
        cells: list[CellEstimate] = []
        axis_breakdown: dict[str, dict[str, int]] = {
            "parsers": {},
            "chunkers": {},
            "embedders": {},
            "vector_stores": {},
            "retrievers": {},
            "generators": {},
        }
        for parser, chunker, embedder, vs, retriever, generator in product(
            spec.parsers,
            spec.chunkers,
            spec.embedders,
            spec.vector_stores,
            spec.retrievers,
            spec.generators,
        ):
            runtime_ms, cost_usd = self._estimate_cell(
                generator, history, calibration_runtime_ms
            )
            cells.append(
                CellEstimate(
                    parser=parser,
                    chunker=chunker,
                    embedder=embedder,
                    vector_store=vs,
                    retriever=retriever,
                    generator=generator,
                    content_hash=content_hash_for(
                        parser=parser,
                        chunker_id=chunker,
                        embedder_id=embedder,
                        vector_store_id=vs,
                    ),
                    estimate_runtime_ms=runtime_ms,
                    estimate_cost_usd=cost_usd,
                )
            )
            for axis_name, value in (
                ("parsers", parser),
                ("chunkers", chunker),
                ("embedders", embedder),
                ("vector_stores", vs),
                ("retrievers", retriever),
                ("generators", generator),
            ):
                axis_breakdown[axis_name][value] = (
                    axis_breakdown[axis_name].get(value, 0) + 1
                )

        cells_runtime = sum(c.estimate_runtime_ms for c in cells)
        new_ingestion_runtime = sum(
            ingestion_runtime_ms for c in unique_ingestions if not c.cached
        )
        total_cost = sum(c.estimate_cost_usd for c in cells)

        return Plan(
            spec=spec,
            cells=cells,
            unique_ingestions=unique_ingestions,
            estimate_runtime_ms=cells_runtime + new_ingestion_runtime,
            estimate_cost_usd=total_cost,
            axis_breakdown=axis_breakdown,
        )

    @staticmethod
    def _estimate_cell(
        generator: str,
        history: list[TraceHistorySample],
        calibration_runtime_ms: float,
    ) -> tuple[float, float]:
        """Median runtime + cost across Traces whose generator matches.

        With no matching history the calibration value seeds runtime
        and cost defaults to $0 — that matches the PRD's "Local-only
        cells contribute $0" rule for the dominant case of "no
        history because the operator hasn't run anything yet."
        """
        matching = [h for h in history if h.generator == generator]
        if not matching:
            return calibration_runtime_ms, 0.0
        runtime = statistics.median(h.duration_ms for h in matching)
        cost = statistics.median(h.cost_usd for h in matching)
        return runtime, cost
