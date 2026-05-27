"""Goldens CRUD + synthesize API (slice 17).

Three dimensions (qa, connections, claims) each get the same shape:

- ``GET    /datasets/{id}/goldens/<dim>`` — list the on-disk entries.
- ``PUT    /datasets/{id}/goldens/<dim>`` — replace the full list with
  the request body (Pydantic-validated against the dimension's schema).

QA additionally exposes:

- ``POST   /datasets/{id}/goldens/qa/synthesize`` — pull chunks from the
  dataset's latest done :class:`~benchrag.ingestion.models.IngestionRun`
  (slice 20: reuses ingested chunks rather than re-parsing the corpus
  folder), sample ``n`` of them, ask the configured Ollama generator
  for one question per chunk, append the entries to ``qa.json`` and
  return them.

The repositories live under :mod:`benchrag.evals.golden`,
:mod:`benchrag.connections.golden`, :mod:`benchrag.claims.golden`. They
already round-trip through Pydantic on save/load; the API layer is a
thin FastAPI wrapper plus the synth helper.
"""

from __future__ import annotations

import random
from pathlib import Path

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from benchrag.claims.golden import GoldenClaim, GoldenClaimRepository
from benchrag.connections.golden import GoldenConnection, GoldenConnectionRepository
from benchrag.datasets.service import DatasetNotFoundError, get_dataset
from benchrag.evals.golden import GoldenQA, GoldenQARepository, default_golden_root
from benchrag.ingestion.runs import list_runs_for_dataset
from benchrag.store.db import connect
from benchrag.vectorstore import VectorStoreError, VectorStoreRegistry


router = APIRouter(prefix="/datasets")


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


class SynthesizeQARequest(BaseModel):
    """Body for ``POST /datasets/{id}/goldens/qa/synthesize``."""

    n: int = Field(gt=0, description="Number of synthetic questions to generate.")
    seed: int | None = Field(
        default=None,
        description="Optional RNG seed so repeat calls sample the same chunks.",
    )


@router.post(
    "/{dataset_id}/goldens/qa/synthesize",
    response_model=list[GoldenQA],
    status_code=status.HTTP_200_OK,
)
def synthesize_qa(dataset_id: int, req: SynthesizeQARequest) -> list[GoldenQA]:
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

    Lazy-imports the Ollama generator so this module stays cheap to
    import in the API smoke tests, which monkeypatch this function
    with a fake.

    Raises :class:`NoDoneIngestionError` when the dataset has no
    completed ingestion yet — the endpoint surfaces this as a 409 so
    the operator knows to run Ingest first.
    """
    del dataset_name  # parity with the test fake; pipeline doesn't need it
    runs = list_runs_for_dataset(connect(), dataset_id)
    latest_done = next((r for r in reversed(runs) if r.status == "done"), None)
    if latest_done is None:
        raise NoDoneIngestionError(
            "no completed ingestion for this dataset — run Ingest first, "
            "then synthesize QA goldens from the resulting chunks"
        )

    registry = VectorStoreRegistry()
    store = registry.build(latest_done.vector_store_id)
    chunks = store.list_chunks(latest_done.collection_name)
    if not chunks:
        raise ValueError(
            f"ingestion run {latest_done.id} reports no chunks in collection "
            f"{latest_done.collection_name!r} — re-ingest before synthesizing"
        )

    from benchrag.evals.generate_qa import generate_synthetic_qa
    from benchrag.generation.ollama import OllamaGenerator
    from benchrag.settings import settings

    generator = OllamaGenerator(model=settings.ollama_model)
    return generate_synthetic_qa(
        chunks=chunks,
        generator=generator,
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
