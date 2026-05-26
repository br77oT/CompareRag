"""Goldens CRUD + synthesize API (slice 17).

Three dimensions (qa, connections, claims) each get the same shape:

- ``GET    /datasets/{id}/goldens/<dim>`` — list the on-disk entries.
- ``PUT    /datasets/{id}/goldens/<dim>`` — replace the full list with
  the request body (Pydantic-validated against the dimension's schema).

QA additionally exposes:

- ``POST   /datasets/{id}/goldens/qa/synthesize`` — parse the dataset's
  corpus PDF, chunk it, sample ``n`` chunks, ask the configured Ollama
  generator for one question per chunk, append the resulting entries to
  ``qa.json`` and return them.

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
from benchrag.store.db import connect

router = APIRouter(prefix="/datasets")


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
            dataset_name=ds.name,
            corpus_path=ds.corpus_path,
            n=req.n,
            seed=req.seed,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _qa_repo().append(ds.name, entries)
    return entries


def _synthesize_qa(
    *,
    dataset_name: str,
    corpus_path: str,
    n: int,
    seed: int | None,
) -> list[GoldenQA]:
    """Parse + chunk the dataset's corpus and run the QA synth pipeline.

    Lazy-imports the heavy dependencies (tiktoken / docling / Ollama)
    so this module stays cheap to import in the API smoke tests, which
    monkeypatch this function with a fake. Production callers
    (``synthesize_qa`` endpoint) take the real implementation.

    ``dataset_name`` is here for parity with the test fake's signature
    and for future dataset-aware tuning; the heavy work only depends
    on ``corpus_path`` + ``n`` + ``seed``.
    """
    del dataset_name  # parity with the test fake; pipeline doesn't need it
    import tiktoken

    from benchrag.chunking import ChunkerRegistry
    from benchrag.evals.generate_qa import generate_synthetic_qa
    from benchrag.generation.ollama import OllamaGenerator
    from benchrag.ingestion.document_processor import parse_pdf
    from benchrag.settings import settings

    enc = tiktoken.get_encoding("cl100k_base")
    chunker = ChunkerRegistry(
        token_counter_factory=lambda: lambda t: len(enc.encode(t))
    ).build(f'structure:{{"target_tokens":{settings.chunk_target_tokens}}}')
    sections = parse_pdf(corpus_path)
    chunks = chunker.chunk(sections, source_path=corpus_path)
    if not chunks:
        raise ValueError(f"no chunks parsed from {corpus_path}")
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
