"""Eval API surface (slice 09).

Two endpoints:

- ``POST /datasets/{id}/evals/run`` — run the QA eval for one approach
  (parser × chunker × embedder × retriever × generator × vector_store)
  against the dataset's golden QA set. Writes an :class:`EvalResultRow`
  and returns it.
- ``GET /datasets/{id}/results`` — list eval rows (consumed by slice
  10's leaderboard).

This module deliberately reuses :mod:`benchrag.api.ingest_query` helpers
(``_build_retriever`` / ``_embedder_for_id`` / ``_vector_store_for_id``
/ ``_generate``) so the eval pipeline is the same code path the live
``/query`` endpoint runs — no second implementation that could drift.
"""

from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from benchrag.api import ingest_query
from benchrag.api.ingest_query import QueryRequest
from benchrag.cost import compute_cost_usd, default_price_table
from benchrag.datasets.service import DatasetNotFoundError, get_dataset
from benchrag.embedding.base import parse_embedder_id
from benchrag.evals.golden import GoldenQARepository, default_golden_root
from benchrag.evals.harness import EvalSample, score_samples
from benchrag.evals.results import EvalResultRow, list_results, save_eval_result
from benchrag.generation.base import (
    GenerationError,
    Generator,
    parse_generator_id,
)
from benchrag.ingestion.runs import collection_name_for_config
from benchrag.settings import settings
from benchrag.store.db import connect
from benchrag.traces.service import save_trace

router = APIRouter(prefix="/datasets")


DEFAULT_JUDGE_ID = "ollama:qwen2.5:14b-instruct"


def _golden_repo() -> GoldenQARepository:
    return GoldenQARepository(root=default_golden_root())


def _build_judge(judge_id: str) -> Generator:
    """Construct the judge :class:`Generator`.

    Routed through :class:`ProviderRegistry` so the same id parsing /
    availability rules apply as for the generator under test. Exposed
    as a module-level function so smoke tests can monkeypatch it with
    a deterministic fake.
    """
    return ingest_query._provider_registry().build(judge_id)


def _family(generator_id: str) -> str:
    """Provider family for the slice-09 judge-bias flag.

    The flag fires when the judge and the generator share a family —
    e.g. both ``ollama:*`` — because the judge then has a known
    self-preference bias toward the generator's outputs. Slice 10's
    leaderboard renders the cell with a ⚠ tooltip in that case; the
    operator should re-run with a cloud judge.
    """
    try:
        provider, _ = parse_generator_id(generator_id)
        return provider
    except ValueError:
        return ""


class EvalRunRequest(BaseModel):
    """Body for ``POST /datasets/{id}/evals/run``."""

    parser: str | None = None
    chunker: str | None = None
    embedder: str | None = None
    vector_store: str | None = None
    retriever: str = "dense"
    generator: str | None = None
    judge: str | None = Field(
        default=None,
        description="Judge model id; defaults to ollama:qwen2.5:14b-instruct.",
    )


class EvalRunResponse(BaseModel):
    """Serialized :class:`EvalResultRow` for the JSON response."""

    id: int
    dataset_id: int
    dimension: str
    parser: str
    chunker: str
    embedder: str
    retriever: str
    generator: str
    vector_store: str
    sample_count: int
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    faithfulness: float
    answer_relevancy: float
    citation_accuracy: float
    stage_p50_ms: dict[str, float]
    stage_p95_ms: dict[str, float]
    total_cost_usd: float
    judge_model: str
    judge_bias_flag: bool
    sample_trace_id: int | None
    created_at: float
    # Slice 14: non-QA dimensions. ``None`` when the dimension wasn't
    # evaluated; a float in ``[0, 1]`` otherwise.
    connection_score: float | None = None
    claim_score: float | None = None
    # Slice 23 follow-up: wall-clock duration of the eval run in ms.
    total_runtime_ms: float | None = None


def _to_response(row: EvalResultRow) -> EvalRunResponse:
    return EvalRunResponse(**row.__dict__)


@router.post("/{dataset_id}/evals/run", response_model=EvalRunResponse)
def run_eval(dataset_id: int, req: EvalRunRequest) -> EvalRunResponse:
    try:
        dataset = get_dataset(connect(), dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    goldens = _golden_repo().load(dataset.name)
    if not goldens:
        raise HTTPException(
            status_code=404,
            detail=(
                f"no golden QA file for dataset {dataset.name!r}; "
                f"run `python -m benchrag.evals.generate_qa --dataset "
                f"{dataset.name} ...` first"
            ),
        )

    parser, chunker_id, embedder_id, vector_store_id = ingest_query._resolve_query_config(
        dataset_id,
        QueryRequest(
            question="",
            parser=req.parser,
            chunker=req.chunker,
            embedder=req.embedder,
            vector_store=req.vector_store,
        ),
    )
    collection = collection_name_for_config(
        dataset_id=dataset_id,
        parser=parser,
        chunker_id=chunker_id,
        embedder_id=embedder_id,
        vector_store_id=vector_store_id,
    )

    try:
        embedder = ingest_query._embedder_for_id(embedder_id)
        store = ingest_query._vector_store_for_id(vector_store_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    generator_id = req.generator or ingest_query._default_generator_id()
    judge_id = req.judge or DEFAULT_JUDGE_ID
    try:
        judge = _build_judge(judge_id)
    except (ValueError, GenerationError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    table = default_price_table()
    samples: list[EvalSample] = []
    sample_trace_id: int | None = None

    # Wall-clock for the whole eval — covers per-sample retrieve +
    # generate *and* judge scoring. Surfaced as ``total_runtime_ms``
    # alongside the existing per-stage p50/p95 (which are sample-
    # aggregates, not totals).
    started_at = time.perf_counter()

    for golden in goldens:
        retriever = ingest_query._build_retriever(
            req.retriever, collection, embedder, store
        )
        result = retriever.retrieve(golden.question, k=settings.retrieval_top_k)
        hits_dump = [h.model_dump() for h in result.hits]

        prompt = ingest_query._build_prompt(golden.question, hits_dump)
        messages = [
            {"role": "system", "content": ingest_query._SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        try:
            gen_out = ingest_query._generate(generator_id, messages)
        except (ValueError, GenerationError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # Per-stage timings for this sample. Retriever sub-stages
        # (embed_query / dense_search / fuse / rerank) carry their own
        # measurements; ``generate`` ms is not separately tracked at
        # this layer in slice 09 — the leaderboard's per-stage column
        # treats unknown stages as 0, which is acceptable for the
        # tracer-bullet pass and gets refined in slice 13 alongside
        # the sweep executor.
        stage_timings = {t.stage_name: float(t.duration_ms) for t in result.timings}

        # Per-sample cost: embed_query (cloud only) + generator IO. We
        # also write a Trace row per sample so the leaderboard can drill
        # into "which question did this approach do worst on?".
        try:
            emb_provider, emb_model = parse_embedder_id(embedder_id)
        except ValueError:
            emb_provider, emb_model = "", ""
        try:
            gen_provider, gen_model = parse_generator_id(gen_out["generator_id"])
        except ValueError:
            gen_provider, gen_model = "", ""
        cost = compute_cost_usd(
            table,
            provider=emb_provider,
            model=emb_model,
            input_tokens=result.prompt_tokens,
            output_tokens=0,
        ) + compute_cost_usd(
            table,
            provider=gen_provider,
            model=gen_model,
            input_tokens=gen_out["prompt_tokens"],
            output_tokens=gen_out["completion_tokens"],
        )
        trace = save_trace(
            connect(),
            dataset_id=dataset_id,
            stages=[
                {
                    "stage_name": t.stage_name,
                    "started_at": 0.0,
                    "duration_ms": t.duration_ms,
                }
                for t in result.timings
            ],
            retrieval_results=hits_dump,
            prompt=prompt,
            prompt_tokens=gen_out["prompt_tokens"],
            completion_tokens=gen_out["completion_tokens"],
            answer=gen_out["answer"],
            retriever=result.retriever,
            generator=gen_out["generator_id"],
            cost_usd=cost,
            prices_as_of=table.dated_as_of,
        )
        if sample_trace_id is None:
            # Pin the first golden's trace as the representative one
            # so slice 10's leaderboard "click row → trace" lands on
            # a stable, reproducible sample (rather than the last one,
            # which would shift as goldens are appended).
            sample_trace_id = trace.id

        samples.append(
            EvalSample(
                question=golden.question,
                expected_chunk_ids=golden.answer_chunk_ids,
                answer=gen_out["answer"],
                retrieved_chunks=hits_dump,
                stage_timings_ms=stage_timings,
                cost_usd=cost,
            )
        )

    scores = score_samples(samples, judge=judge, k=settings.retrieval_top_k)

    judge_bias_flag = (
        bool(judge.generator_id)
        and bool(generator_id)
        and _family(judge.generator_id) == _family(generator_id)
    )

    total_runtime_ms = (time.perf_counter() - started_at) * 1000.0

    row = save_eval_result(
        connect(),
        dataset_id=dataset_id,
        parser=parser,
        chunker=chunker_id,
        embedder=embedder_id,
        retriever=req.retriever,
        generator=generator_id,
        vector_store=vector_store_id,
        scores=scores,
        judge_bias_flag=judge_bias_flag,
        sample_trace_id=sample_trace_id,
        total_runtime_ms=total_runtime_ms,
    )
    return _to_response(row)


@router.get("/{dataset_id}/results", response_model=list[EvalRunResponse])
def list_eval_results(dataset_id: int) -> list[EvalRunResponse]:
    try:
        get_dataset(connect(), dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    rows = list_results(connect(), dataset_id)
    return [_to_response(r) for r in rows]
