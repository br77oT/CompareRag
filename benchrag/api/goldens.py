"""Goldens CRUD + synthesize API (slice 17 + 23).

Three dimensions (qa, connections, claims) each get the same shape:

- ``GET    /datasets/{id}/goldens/<dim>`` — list the on-disk entries.
- ``PUT    /datasets/{id}/goldens/<dim>`` — replace the full list with
  the request body (Pydantic-validated against the dimension's schema).
- ``POST   /datasets/{id}/goldens/<dim>/synthesize`` — generate ``n``
  synthetic entries for that one dimension and append to the on-disk
  file.

Slice 23 adds the one-click orchestrator:

- ``POST   /datasets/{id}/goldens/synthesize-all`` — kick off a
  background thread that runs all three synthesisers in sequence,
  publishing per-item events to the goldens event bus. Returns
  immediately with a ``job_id``.
- ``GET    /datasets/{id}/goldens/synthesize-all/{job_id}/events`` —
  server-sent events stream of synthesis progress.

The repositories live under :mod:`benchrag.evals.golden`,
:mod:`benchrag.connections.golden`, :mod:`benchrag.claims.golden`. They
already round-trip through Pydantic on save/load; the API layer is a
thin FastAPI wrapper plus the synth helpers + orchestrator.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import threading
import traceback
import uuid
from pathlib import Path
from typing import AsyncIterator

logger = logging.getLogger(__name__)

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from benchrag.claims.golden import GoldenClaim, GoldenClaimRepository
from benchrag.connections.golden import GoldenConnection, GoldenConnectionRepository
from benchrag.datasets.service import DatasetNotFoundError, get_dataset
from benchrag.evals.golden import GoldenQA, GoldenQARepository, default_golden_root
from benchrag.generation.base import Generator
from benchrag.goldens.events import (
    TERMINAL_EVENT_TYPES,
    GoldensEventBus,
)
from benchrag.ingestion.runs import list_runs_for_dataset
from benchrag.models.chunk import Chunk
from benchrag.store.db import connect
from benchrag.vectorstore import VectorStoreError, VectorStoreRegistry


router = APIRouter(prefix="/datasets")


# Module-level singleton so the writer (synth thread) and reader (SSE
# handler) share the same in-memory log. Exposed via :func:`event_bus`
# so tests can swap it for a fresh instance.
_event_bus = GoldensEventBus()


def event_bus() -> GoldensEventBus:
    """Indirection so tests can substitute a fresh bus per test."""
    return _event_bus


class NoDoneIngestionError(LookupError):
    """The dataset has no completed ingestion to source chunks from."""


def _goldens_root() -> Path:
    """Module-level indirection so tests can swap to a ``tmp_path``."""
    return default_golden_root()


def _qa_repo() -> GoldenQARepository:
    return GoldenQARepository(root=_goldens_root())


def _connection_repo() -> GoldenConnectionRepository:
    return GoldenConnectionRepository(root=_goldens_root())


def _claim_repo() -> GoldenClaimRepository:
    return GoldenClaimRepository(root=_goldens_root())


def _dataset_or_404(dataset_id: int):
    try:
        return get_dataset(connect(), dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _load_corpus_chunks(dataset_id: int) -> list[Chunk]:
    """Find the latest done ingestion + load its chunks.

    Shared by every synth helper (qa, connections, claims, and the
    orchestrator) so we don't re-derive the "which collection" logic
    in four places.

    Raises:
      * :class:`NoDoneIngestionError` when no done ingestion exists.
      * :class:`ValueError` with a "re-ingest" hint when the SQLite row
        points at a collection the vector store has lost (slice-21
        already handles this on the ``/ingest`` write path; the synth
        read path needs the same drift check or we'd surface a raw
        ``UnexpectedResponse: 404`` from Qdrant to the operator).
      * :class:`ValueError` when the collection exists but is empty.
    """
    runs = list_runs_for_dataset(connect(), dataset_id)
    latest_done = next((r for r in reversed(runs) if r.status == "done"), None)
    if latest_done is None:
        raise NoDoneIngestionError(
            "no completed ingestion for this dataset — run Ingest first, "
            "then synthesize goldens from the resulting chunks"
        )
    store = VectorStoreRegistry().build(latest_done.vector_store_id)
    if not store.collection_exists(latest_done.collection_name):
        raise ValueError(
            f"ingestion run {latest_done.id} points at collection "
            f"{latest_done.collection_name!r} but the vector store has "
            f"lost it (Qdrant was reset, or the collection was deleted). "
            f"Re-ingest the dataset on the Ingest page to rebuild it."
        )
    chunks = store.list_chunks(latest_done.collection_name)
    if not chunks:
        raise ValueError(
            f"ingestion run {latest_done.id} reports no chunks in collection "
            f"{latest_done.collection_name!r} — re-ingest before synthesizing"
        )
    return chunks


def _build_generator() -> Generator:
    """Construct the configured Ollama generator.

    Lazy-imports so the module is cheap to load in API smoke tests
    that don't exercise synthesis.
    """
    from benchrag.generation.ollama import OllamaGenerator
    from benchrag.settings import settings

    return OllamaGenerator(model=settings.ollama_model)


# --- QA ----------------------------------------------------------------


@router.get("/{dataset_id}/goldens/qa", response_model=list[GoldenQA])
def list_qa(dataset_id: int) -> list[GoldenQA]:
    ds = _dataset_or_404(dataset_id)
    return _qa_repo().load(ds.name)


@router.put("/{dataset_id}/goldens/qa", response_model=list[GoldenQA])
def put_qa(dataset_id: int, entries: list[GoldenQA]) -> list[GoldenQA]:
    ds = _dataset_or_404(dataset_id)
    _qa_repo().save(ds.name, entries)
    return entries


class SynthesizeRequest(BaseModel):
    """Shared body for the three per-dimension synthesize endpoints."""

    n: int = Field(gt=0, description="Number of synthetic entries to generate.")
    seed: int | None = Field(
        default=None,
        description="Optional RNG seed so repeat calls sample the same chunks.",
    )


@router.post(
    "/{dataset_id}/goldens/qa/synthesize",
    response_model=list[GoldenQA],
    status_code=status.HTTP_200_OK,
)
def synthesize_qa(dataset_id: int, req: SynthesizeRequest) -> list[GoldenQA]:
    ds = _dataset_or_404(dataset_id)
    try:
        entries = _synthesize_qa(
            dataset_id=dataset_id,
            dataset_name=ds.name,
            n=req.n,
            seed=req.seed,
        )
    except NoDoneIngestionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except VectorStoreError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _qa_repo().append(ds.name, entries)
    return entries


def _synthesize_qa(
    *,
    dataset_id: int,
    dataset_name: str,
    n: int,
    seed: int | None,
) -> list[GoldenQA]:
    """Source chunks from the dataset's latest done ingestion + synth QA.

    Slice 20 fix: the old implementation called ``parse_pdf`` on
    ``Dataset.corpus_path`` directly, which broke with
    ``IsADirectoryError`` because corpus_path is the folder containing
    PDFs, not a single file. Reusing already-ingested chunks also
    avoids: re-parsing a 20 s document, picking *which* PDF in a
    multi-doc corpus, and drifting between the chunker the goldens
    were generated against and the one queries hit.

    Lazy-imports the synth function so this module stays cheap to
    import in the API smoke tests, which monkeypatch this function
    with a fake.
    """
    del dataset_name  # parity with the test fake; pipeline doesn't need it
    chunks = _load_corpus_chunks(dataset_id)

    from benchrag.evals.generate_qa import generate_synthetic_qa

    return generate_synthetic_qa(
        chunks=chunks,
        generator=_build_generator(),
        n=n,
        rng=random.Random(seed) if seed is not None else None,
    )


# --- Connections ------------------------------------------------------


@router.get(
    "/{dataset_id}/goldens/connections",
    response_model=list[GoldenConnection],
)
def list_connections(dataset_id: int) -> list[GoldenConnection]:
    ds = _dataset_or_404(dataset_id)
    return _connection_repo().load(ds.name)


@router.put(
    "/{dataset_id}/goldens/connections",
    response_model=list[GoldenConnection],
)
def put_connections(
    dataset_id: int, entries: list[GoldenConnection]
) -> list[GoldenConnection]:
    ds = _dataset_or_404(dataset_id)
    _connection_repo().save(ds.name, entries)
    return entries


@router.post(
    "/{dataset_id}/goldens/connections/synthesize",
    response_model=list[GoldenConnection],
    status_code=status.HTTP_200_OK,
)
def synthesize_connections(
    dataset_id: int, req: SynthesizeRequest
) -> list[GoldenConnection]:
    ds = _dataset_or_404(dataset_id)
    try:
        entries = _synthesize_connections(
            dataset_id=dataset_id,
            dataset_name=ds.name,
            n=req.n,
            seed=req.seed,
        )
    except NoDoneIngestionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except VectorStoreError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _connection_repo().append(ds.name, entries)
    return entries


def _synthesize_connections(
    *,
    dataset_id: int,
    dataset_name: str,
    n: int,
    seed: int | None,
) -> list[GoldenConnection]:
    del dataset_name
    chunks = _load_corpus_chunks(dataset_id)

    from benchrag.connections.generate import generate_synthetic_connections

    return generate_synthetic_connections(
        chunks=chunks,
        generator=_build_generator(),
        n=n,
        rng=random.Random(seed) if seed is not None else None,
    )


# --- Claims -----------------------------------------------------------


@router.get(
    "/{dataset_id}/goldens/claims",
    response_model=list[GoldenClaim],
)
def list_claims(dataset_id: int) -> list[GoldenClaim]:
    ds = _dataset_or_404(dataset_id)
    return _claim_repo().load(ds.name)


@router.put(
    "/{dataset_id}/goldens/claims",
    response_model=list[GoldenClaim],
)
def put_claims(dataset_id: int, entries: list[GoldenClaim]) -> list[GoldenClaim]:
    ds = _dataset_or_404(dataset_id)
    _claim_repo().save(ds.name, entries)
    return entries


@router.post(
    "/{dataset_id}/goldens/claims/synthesize",
    response_model=list[GoldenClaim],
    status_code=status.HTTP_200_OK,
)
def synthesize_claims(
    dataset_id: int, req: SynthesizeRequest
) -> list[GoldenClaim]:
    ds = _dataset_or_404(dataset_id)
    try:
        entries = _synthesize_claims(
            dataset_id=dataset_id,
            dataset_name=ds.name,
            n=req.n,
            seed=req.seed,
        )
    except NoDoneIngestionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except VectorStoreError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _claim_repo().append(ds.name, entries)
    return entries


def _synthesize_claims(
    *,
    dataset_id: int,
    dataset_name: str,
    n: int,
    seed: int | None,
) -> list[GoldenClaim]:
    del dataset_name
    chunks = _load_corpus_chunks(dataset_id)

    from benchrag.claims.generate import generate_synthetic_claims

    return generate_synthetic_claims(
        chunks=chunks,
        generator=_build_generator(),
        n=n,
        rng=random.Random(seed) if seed is not None else None,
    )


# --- Synthesize-all orchestrator (slice 23) ---------------------------


class SynthesizeAllRequest(BaseModel):
    """Body for ``POST /datasets/{id}/goldens/synthesize-all``."""

    n: int = Field(
        gt=0,
        description=(
            "Number of synthetic entries to generate for each of the three "
            "dimensions (QA, connections, claims). Capped per-dimension by "
            "the corpus size — see each generator for specifics."
        ),
    )
    seed: int | None = Field(
        default=None,
        description="Optional RNG seed shared across the three samplers.",
    )


@router.post(
    "/{dataset_id}/goldens/synthesize-all",
    status_code=status.HTTP_202_ACCEPTED,
)
def synthesize_all(dataset_id: int, req: SynthesizeAllRequest) -> dict:
    """Kick off a one-click bootstrap of all three golden dimensions.

    Returns immediately with a ``job_id`` the operator's browser can use
    to subscribe to the SSE event stream. The actual work happens on a
    daemon thread so HTTP doesn't block on minutes of LLM calls.

    Failures during synthesis are reported via a terminal
    ``synth_error`` event on the bus rather than an HTTP error — the
    request has already returned by then.
    """
    ds = _dataset_or_404(dataset_id)
    job_id = str(uuid.uuid4())
    _spawn_synth_all(
        dataset_id=dataset_id,
        dataset_name=ds.name,
        job_id=job_id,
        n=req.n,
        seed=req.seed,
    )
    return {"job_id": job_id}


def _spawn_synth_all(
    *,
    dataset_id: int,
    dataset_name: str,
    job_id: str,
    n: int,
    seed: int | None,
) -> None:
    """Thread launcher kept as a module-level indirection.

    Tests substitute this with an inline call so they don't have to
    poll the bus for completion.
    """

    def _target() -> None:
        try:
            _run_synth_all(
                dataset_id=dataset_id,
                dataset_name=dataset_name,
                job_id=job_id,
                n=n,
                seed=seed,
            )
        except Exception as exc:  # noqa: BLE001 — never let the thread die silently
            # Belt-and-braces: any unhandled exception bubbles up here
            # and surfaces to the UI via the bus. Without this, a bug
            # in the orchestrator leaves the operator staring at a
            # forever-"Starting…" button.
            logger.exception("synth-all thread %s crashed", job_id)
            event_bus().publish(
                job_id=job_id,
                event={
                    "type": "synth_error",
                    "dimension": None,
                    "message": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
            )

    logger.info("spawning synth-all thread for job %s (dataset=%s, n=%s)", job_id, dataset_id, n)
    thread = threading.Thread(
        target=_target, name=f"synth-all-{job_id}", daemon=True
    )
    thread.start()


def _run_synth_all(
    *,
    dataset_id: int,
    dataset_name: str,
    job_id: str,
    n: int,
    seed: int | None,
) -> None:
    """Run QA → connections → claims synthesis in sequence.

    Publishes ``synth_started`` / ``synth_item`` /
    ``synth_dimension_done`` events to the goldens event bus per
    dimension, with a final ``synth_done`` (or ``synth_error`` on
    fatal failure).
    """
    bus = event_bus()
    logger.info("synth-all job %s starting (dataset=%s, n=%s)", job_id, dataset_id, n)
    try:
        chunks = _load_corpus_chunks(dataset_id)
    except Exception as exc:  # noqa: BLE001 — catch QdrantClient / network errors too
        # NoDoneIngestionError / ValueError / VectorStoreError are the
        # *expected* shapes; we deliberately swallow anything else here
        # so a Qdrant outage or driver bug shows up in the UI rather
        # than the thread dying mid-poll.
        logger.exception("synth-all %s could not load corpus chunks", job_id)
        bus.publish(
            job_id=job_id,
            event={
                "type": "synth_error",
                "dimension": None,
                "message": f"could not load corpus chunks: {type(exc).__name__}: {exc}",
            },
        )
        return

    try:
        generator = _build_generator()
    except Exception as exc:  # noqa: BLE001 — surface anything from generator init
        bus.publish(
            job_id=job_id,
            event={
                "type": "synth_error",
                "dimension": None,
                "message": f"could not build generator: {exc}",
            },
        )
        return

    rng_for = lambda salt: (  # noqa: E731 — small helper, keeps three calls tidy
        random.Random(seed + salt) if seed is not None else None
    )

    counts: dict[str, int] = {}

    # QA
    try:
        from benchrag.evals.generate_qa import generate_synthetic_qa

        qa_total = min(n, len(chunks))
        bus.publish(
            job_id=job_id,
            event={"type": "synth_started", "dimension": "qa", "total": qa_total},
        )
        qa_entries = generate_synthetic_qa(
            chunks=chunks,
            generator=generator,
            n=n,
            rng=rng_for(0),
            on_progress=lambda i, total, entry: bus.publish(
                job_id=job_id,
                event={
                    "type": "synth_item",
                    "dimension": "qa",
                    "index": i,
                    "total": total,
                    "id": entry.id,
                },
            ),
        )
        if qa_entries:
            _qa_repo().append(dataset_name, qa_entries)
        counts["qa"] = len(qa_entries)
        bus.publish(
            job_id=job_id,
            event={
                "type": "synth_dimension_done",
                "dimension": "qa",
                "count": len(qa_entries),
            },
        )
    except Exception as exc:  # noqa: BLE001
        bus.publish(
            job_id=job_id,
            event={
                "type": "synth_error",
                "dimension": "qa",
                "message": str(exc),
            },
        )
        return

    # Connections
    try:
        from benchrag.connections.generate import generate_synthetic_connections

        conn_total = min(n, len(chunks) // 2)
        bus.publish(
            job_id=job_id,
            event={
                "type": "synth_started",
                "dimension": "connections",
                "total": conn_total,
            },
        )
        conn_entries = generate_synthetic_connections(
            chunks=chunks,
            generator=generator,
            n=n,
            rng=rng_for(1),
            on_progress=lambda i, total, entry: bus.publish(
                job_id=job_id,
                event={
                    "type": "synth_item",
                    "dimension": "connections",
                    "index": i,
                    "total": total,
                    "id": entry.id,
                },
            ),
        )
        if conn_entries:
            _connection_repo().append(dataset_name, conn_entries)
        counts["connections"] = len(conn_entries)
        bus.publish(
            job_id=job_id,
            event={
                "type": "synth_dimension_done",
                "dimension": "connections",
                "count": len(conn_entries),
            },
        )
    except Exception as exc:  # noqa: BLE001
        bus.publish(
            job_id=job_id,
            event={
                "type": "synth_error",
                "dimension": "connections",
                "message": str(exc),
            },
        )
        return

    # Claims
    try:
        from benchrag.claims.generate import generate_synthetic_claims

        claim_total = min(n, len(chunks))
        bus.publish(
            job_id=job_id,
            event={
                "type": "synth_started",
                "dimension": "claims",
                "total": claim_total,
            },
        )
        claim_entries = generate_synthetic_claims(
            chunks=chunks,
            generator=generator,
            n=n,
            rng=rng_for(2),
            on_progress=lambda i, total, entry: bus.publish(
                job_id=job_id,
                event={
                    "type": "synth_item",
                    "dimension": "claims",
                    "index": i,
                    "total": total,
                    "id": entry.id,
                },
            ),
        )
        if claim_entries:
            _claim_repo().append(dataset_name, claim_entries)
        counts["claims"] = len(claim_entries)
        bus.publish(
            job_id=job_id,
            event={
                "type": "synth_dimension_done",
                "dimension": "claims",
                "count": len(claim_entries),
            },
        )
    except Exception as exc:  # noqa: BLE001
        bus.publish(
            job_id=job_id,
            event={
                "type": "synth_error",
                "dimension": "claims",
                "message": str(exc),
            },
        )
        return

    bus.publish(job_id=job_id, event={"type": "synth_done", "counts": counts})


@router.get("/{dataset_id}/goldens/synthesize-all/{job_id}/events")
async def synth_events_stream(
    dataset_id: int, job_id: str
) -> StreamingResponse:
    """Server-sent-events stream for one in-flight synthesize-all job.

    Mirrors the sweep events handler: drains the buffered log first
    (so a late connection catches up on what it missed), then short-
    polls for new events until a terminal one arrives.
    """
    _dataset_or_404(dataset_id)
    sub = event_bus().subscribe(job_id=job_id)

    async def gen() -> AsyncIterator[bytes]:
        terminal_seen = False
        while not terminal_seen:
            for evt in sub.drain():
                yield f"data: {json.dumps(evt)}\n\n".encode("utf-8")
                if evt.get("type") in TERMINAL_EVENT_TYPES:
                    terminal_seen = True
            if terminal_seen:
                break
            await asyncio.sleep(0.05)

    return StreamingResponse(gen(), media_type="text/event-stream")
