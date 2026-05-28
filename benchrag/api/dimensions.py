"""API surface for the Connections + Claims dimensions (slice 14).

Four endpoints, split by intent:

- ``POST /datasets/{id}/connect`` — Chat mode "Connect". Drives the
  live :class:`ConnectionService` and returns the
  :class:`ConnectionReport`.
- ``POST /datasets/{id}/claim`` — Chat mode "Claim". Drives the live
  :class:`ClaimService` and returns the :class:`ClaimVerdict`.
- ``POST /datasets/{id}/evals/connect`` — runs the connection metric
  against the dataset's golden connections file and persists an
  :class:`EvalResultRow` with ``dimension="connection"``.
- ``POST /datasets/{id}/evals/claim`` — same for claims.

The two eval endpoints reuse the existing :func:`_resolve_query_config`
+ retriever-builder helpers in :mod:`benchrag.api.ingest_query` so the
approach selection (parser × chunker × embedder × retriever ×
generator × vector_store) is consistent with the QA evals.
"""

from __future__ import annotations

import time
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from benchrag.api import ingest_query
from benchrag.api.evals import (
    DEFAULT_JUDGE_ID,
    EvalRunRequest,
    EvalRunResponse,
    _family,
    _to_response,
)
from benchrag.api.ingest_query import QueryRequest, RetrieverName
from benchrag.claims.golden import GoldenClaimRepository
from benchrag.claims.metrics import score_claim_predictions
from benchrag.claims.models import ClaimVerdict
from benchrag.claims.service import ClaimService
from benchrag.connections.golden import GoldenConnectionRepository
from benchrag.connections.metrics import score_connection_predictions
from benchrag.connections.models import ConnectionReport
from benchrag.connections.service import ConnectionService
from benchrag.datasets.service import DatasetNotFoundError, get_dataset
from benchrag.evals.golden import default_golden_root
from benchrag.evals.harness import EvalScores
from benchrag.evals.results import save_eval_result
from benchrag.generation.base import GenerationError, Generator
from benchrag.ingestion.runs import collection_name_for_config
from benchrag.settings import settings
from benchrag.store.db import connect

router = APIRouter(prefix="/datasets")


def _goldens_root() -> Path:
    """Module-level seam so smoke tests can point at a tmp_path."""
    return default_golden_root()


def _connections_repo() -> GoldenConnectionRepository:
    return GoldenConnectionRepository(root=_goldens_root())


def _claims_repo() -> GoldenClaimRepository:
    return GoldenClaimRepository(root=_goldens_root())


def _build_generator(generator_id: str) -> Generator:
    """Construct the live generator for a Chat-mode call.

    Mirrors ``_build_judge`` in :mod:`benchrag.api.evals` so the same
    id-parsing / availability rules apply — and so tests can
    monkeypatch a deterministic fake in one place.
    """
    return ingest_query._provider_registry().build(generator_id)


def _build_judge(judge_id: str) -> Generator:
    return ingest_query._provider_registry().build(judge_id)


class ConnectRequest(BaseModel):
    """Body for ``POST /datasets/{id}/connect``."""

    idea_a: str
    idea_b: str
    retriever: RetrieverName = "dense"
    parser: str | None = None
    chunker: str | None = None
    embedder: str | None = None
    vector_store: str | None = None
    generator: str | None = Field(
        default=None,
        description="Generator id; defaults to local Ollama.",
    )


class ClaimRequest(BaseModel):
    """Body for ``POST /datasets/{id}/claim``."""

    claim: str
    retriever: RetrieverName = "dense"
    parser: str | None = None
    chunker: str | None = None
    embedder: str | None = None
    vector_store: str | None = None
    generator: str | None = None


def _build_pipeline(dataset_id: int, retriever_name: RetrieverName, *, parser, chunker, embedder, vector_store):
    parser_id, chunker_id, embedder_id, vector_store_id = ingest_query._resolve_query_config(
        dataset_id,
        QueryRequest(
            question="",
            parser=parser,
            chunker=chunker,
            embedder=embedder,
            vector_store=vector_store,
        ),
    )
    collection = collection_name_for_config(
        dataset_id=dataset_id,
        parser=parser_id,
        chunker_id=chunker_id,
        embedder_id=embedder_id,
        vector_store_id=vector_store_id,
    )
    embedder_inst = ingest_query._embedder_for_id(embedder_id)
    store = ingest_query._vector_store_for_id(vector_store_id)
    retriever = ingest_query._build_retriever(retriever_name, collection, embedder_inst, store)
    return retriever, (parser_id, chunker_id, embedder_id, vector_store_id)


@router.post("/{dataset_id}/connect", response_model=ConnectionReport)
def connect_ideas(dataset_id: int, req: ConnectRequest) -> ConnectionReport:
    try:
        get_dataset(connect(), dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        retriever, _ = _build_pipeline(
            dataset_id,
            req.retriever,
            parser=req.parser,
            chunker=req.chunker,
            embedder=req.embedder,
            vector_store=req.vector_store,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    generator_id = req.generator or ingest_query._default_generator_id()
    try:
        generator = _build_generator(generator_id)
    except (ValueError, GenerationError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    service = ConnectionService(
        retriever=retriever, generator=generator, k=settings.retrieval_top_k
    )
    return service.analyze(req.idea_a, req.idea_b)


@router.post("/{dataset_id}/claim", response_model=ClaimVerdict)
def claim_adjudicate(dataset_id: int, req: ClaimRequest) -> ClaimVerdict:
    try:
        get_dataset(connect(), dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        retriever, _ = _build_pipeline(
            dataset_id,
            req.retriever,
            parser=req.parser,
            chunker=req.chunker,
            embedder=req.embedder,
            vector_store=req.vector_store,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    generator_id = req.generator or ingest_query._default_generator_id()
    try:
        generator = _build_generator(generator_id)
    except (ValueError, GenerationError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    service = ClaimService(
        retriever=retriever, generator=generator, k=settings.retrieval_top_k
    )
    return service.analyze(req.claim)


def _zero_scores(*, dimension: str, judge_id: str, sample_count: int) -> EvalScores:
    """Build an :class:`EvalScores` aggregate for a non-QA dimension.

    The QA-shaped fields are zeroed because this row is a connection /
    claim eval; the leaderboard's composite SCORE column reads the
    dimension-specific field when present and falls back to 0 for the
    others, so leaving the QA numbers at 0 doesn't mis-rank QA rows
    against connection rows (they're separate rows for the same
    approach + dataset, different dimensions).
    """
    return EvalScores(
        sample_count=sample_count,
        recall_at_k=0.0,
        mrr=0.0,
        ndcg_at_k=0.0,
        faithfulness=0.0,
        answer_relevancy=0.0,
        citation_accuracy=0.0,
        stage_p50_ms={},
        stage_p95_ms={},
        total_cost_usd=0.0,
        judge_model=judge_id,
        connection_score=None,
        claim_score=None,
    )


@router.post("/{dataset_id}/evals/connect", response_model=EvalRunResponse)
def run_connection_eval(dataset_id: int, req: EvalRunRequest) -> EvalRunResponse:
    try:
        dataset = get_dataset(connect(), dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    goldens = _connections_repo().load(dataset.name)
    if not goldens:
        raise HTTPException(
            status_code=404,
            detail=f"no golden connections file for dataset {dataset.name!r}",
        )

    try:
        retriever, (parser_id, chunker_id, embedder_id, vector_store_id) = _build_pipeline(
            dataset_id,
            req.retriever,
            parser=req.parser,
            chunker=req.chunker,
            embedder=req.embedder,
            vector_store=req.vector_store,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    generator_id = req.generator or ingest_query._default_generator_id()
    judge_id = req.judge or DEFAULT_JUDGE_ID
    try:
        generator = _build_generator(generator_id)
        judge = _build_judge(judge_id)
    except (ValueError, GenerationError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    service = ConnectionService(
        retriever=retriever, generator=generator, k=settings.retrieval_top_k
    )

    started_at = time.perf_counter()
    sub_scores: list[float] = []
    for g in goldens:
        report = service.analyze(g.idea_a, g.idea_b)
        sub = score_connection_predictions(report, [g], judge=judge)
        sub_scores.append(sub.connection_score)
    connection_score = sum(sub_scores) / len(sub_scores) if sub_scores else 0.0
    total_runtime_ms = (time.perf_counter() - started_at) * 1000.0

    scores = _zero_scores(
        dimension="connection", judge_id=judge_id, sample_count=len(goldens)
    )
    scores = EvalScores(**{**scores.__dict__, "connection_score": connection_score})

    judge_bias_flag = (
        bool(judge.generator_id)
        and bool(generator_id)
        and _family(judge.generator_id) == _family(generator_id)
    )
    row = save_eval_result(
        connect(),
        dataset_id=dataset_id,
        parser=parser_id,
        chunker=chunker_id,
        embedder=embedder_id,
        retriever=req.retriever,
        generator=generator_id,
        vector_store=vector_store_id,
        scores=scores,
        judge_bias_flag=judge_bias_flag,
        dimension="connection",
        total_runtime_ms=total_runtime_ms,
    )
    return _to_response(row)


@router.post("/{dataset_id}/evals/claim", response_model=EvalRunResponse)
def run_claim_eval(dataset_id: int, req: EvalRunRequest) -> EvalRunResponse:
    try:
        dataset = get_dataset(connect(), dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    goldens = _claims_repo().load(dataset.name)
    if not goldens:
        raise HTTPException(
            status_code=404,
            detail=f"no golden claims file for dataset {dataset.name!r}",
        )

    try:
        retriever, (parser_id, chunker_id, embedder_id, vector_store_id) = _build_pipeline(
            dataset_id,
            req.retriever,
            parser=req.parser,
            chunker=req.chunker,
            embedder=req.embedder,
            vector_store=req.vector_store,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    generator_id = req.generator or ingest_query._default_generator_id()
    judge_id = req.judge or DEFAULT_JUDGE_ID
    try:
        generator = _build_generator(generator_id)
        _ = _build_judge(judge_id)  # only used for the bias flag below
    except (ValueError, GenerationError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    service = ClaimService(
        retriever=retriever, generator=generator, k=settings.retrieval_top_k
    )

    started_at = time.perf_counter()
    predictions: dict[str, ClaimVerdict] = {}
    for g in goldens:
        predictions[g.id] = service.analyze(g.claim)
    result = score_claim_predictions(predictions, goldens)
    total_runtime_ms = (time.perf_counter() - started_at) * 1000.0

    scores = _zero_scores(
        dimension="claim", judge_id=judge_id, sample_count=len(goldens)
    )
    scores = EvalScores(**{**scores.__dict__, "claim_score": result.claim_score})

    judge_bias_flag = (
        bool(judge_id)
        and bool(generator_id)
        and _family(judge_id) == _family(generator_id)
    )
    row = save_eval_result(
        connect(),
        dataset_id=dataset_id,
        parser=parser_id,
        chunker=chunker_id,
        embedder=embedder_id,
        retriever=req.retriever,
        generator=generator_id,
        vector_store=vector_store_id,
        scores=scores,
        judge_bias_flag=judge_bias_flag,
        dimension="claim",
        total_runtime_ms=total_runtime_ms,
    )
    return _to_response(row)
