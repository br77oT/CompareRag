"""Dataset-scoped ingestion + query endpoints.

Both endpoints accept ``dataset_id`` as a path parameter. Slice 02 maps a
dataset 1:1 to a Qdrant collection; slice 07 generalises this to
content-addressed collections across the (parser, chunker, embedder) tuple.

Slice 04 introduces the Retriever strategy axis. Ingestion now writes both
dense and sparse vectors so any of the four retrievers (dense / bm25 /
hybrid / hybrid_rerank) can run against the same collection. Queries accept
a ``retriever`` field.
"""

from __future__ import annotations

import functools
from typing import Literal

import tiktoken
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from benchrag.datasets.service import (
    DatasetNotFoundError,
    collection_name_for,
    get_dataset,
)
from benchrag.embedding.bge import BGEEmbedder
from benchrag.generation.ollama import OllamaGenerationError, chat
from benchrag.ingestion.chunker import StructureAwareChunker
from benchrag.ingestion.document_processor import parse_pdf
from benchrag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HashedBM25Encoder,
    HybridRerankRetriever,
    HybridRetriever,
    RetrievalResult,
    Retriever,
)
from benchrag.retrieval.rerank import default_bge_reranker_factory
from benchrag.settings import settings
from benchrag.store import qdrant
from benchrag.store.db import connect
from benchrag.traces.service import save_trace
from benchrag.traces.tracer import Tracer

router = APIRouter(prefix="/datasets")


RetrieverName = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


class IngestRequest(BaseModel):
    path: str = Field(..., description="Absolute path to a PDF on disk")


class IngestResponse(BaseModel):
    chunks_ingested: int
    collection: str


class QueryRequest(BaseModel):
    question: str
    retriever: RetrieverName = "dense"


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    score: float
    heading_path: list[str] = []
    page: int | None = None


class QueryResponse(BaseModel):
    answer: str
    retrieved: list[RetrievedChunk]
    trace_id: int
    retriever: RetrieverName


@functools.lru_cache(maxsize=1)
def _embedder() -> BGEEmbedder:
    return BGEEmbedder(settings.embedding_model)


@functools.lru_cache(maxsize=1)
def _sparse_encoder() -> HashedBM25Encoder:
    return HashedBM25Encoder()


@functools.lru_cache(maxsize=1)
def _chunker() -> StructureAwareChunker:
    enc = tiktoken.get_encoding("cl100k_base")
    return StructureAwareChunker(
        target_tokens=settings.chunk_target_tokens,
        token_counter=lambda t: len(enc.encode(t)),
    )


def _require_dataset(dataset_id: int) -> str:
    try:
        get_dataset(connect(), dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return collection_name_for(dataset_id)


def _build_retriever(name: RetrieverName, collection: str) -> Retriever:
    """Construct a Retriever instance for ``name`` against ``collection``.

    The cross-encoder used by ``hybrid_rerank`` is *not* loaded here; the
    factory is passed in and only invoked on the first ``retrieve`` call.
    """
    embedder = _embedder()
    encoder = _sparse_encoder()
    dense = DenseRetriever(embedder=embedder, store=qdrant, collection=collection)
    bm25 = BM25Retriever(encoder=encoder, store=qdrant, collection=collection)
    if name == "dense":
        return dense
    if name == "bm25":
        return bm25
    hybrid = HybridRetriever(dense=dense, bm25=bm25, candidate_k=20)
    if name == "hybrid":
        return hybrid
    if name == "hybrid_rerank":
        return HybridRerankRetriever(
            hybrid=hybrid,
            model_factory=default_bge_reranker_factory,
            candidate_k=20,
        )
    raise HTTPException(status_code=400, detail=f"unknown retriever: {name}")


@router.post("/{dataset_id}/ingest", response_model=IngestResponse)
def ingest(dataset_id: int, req: IngestRequest) -> IngestResponse:
    collection = _require_dataset(dataset_id)

    try:
        sections = parse_pdf(req.path)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"file not found: {req.path}") from None

    chunks = _chunker().chunk(sections, source_path=req.path)
    if not chunks:
        raise HTTPException(status_code=422, detail="no extractable text in document")

    embedder = _embedder()
    qdrant.ensure_collection(collection, embedder.dimension)
    dense_vectors = embedder.embed([c.text for c in chunks])
    sparse_vectors = [_sparse_encoder().encode_doc(c.text) for c in chunks]
    qdrant.upsert_chunks(collection, chunks, dense_vectors, sparse_vectors)

    return IngestResponse(chunks_ingested=len(chunks), collection=collection)


@router.post("/{dataset_id}/query", response_model=QueryResponse)
def query(dataset_id: int, req: QueryRequest) -> QueryResponse:
    collection = _require_dataset(dataset_id)

    tracer = Tracer()
    retriever = _build_retriever(req.retriever, collection)

    result: RetrievalResult = retriever.retrieve(
        req.question, k=settings.retrieval_top_k
    )

    # The retriever already records its own per-sub-stage timings
    # (embed_query / dense_search / sparse_search / fuse / rerank); promote
    # them up onto the Trace as first-class stages.
    for t in result.timings:
        tracer.stages.append(
            {
                "stage_name": t.stage_name,
                "started_at": 0.0,
                "duration_ms": t.duration_ms,
            }
        )

    hits = [h.model_dump() for h in result.hits]
    if not hits:
        raise HTTPException(status_code=409, detail="no documents ingested yet")

    prompt = _build_prompt(req.question, hits)
    try:
        with tracer.stage("generate"):
            out = chat(
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ]
            )
    except OllamaGenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    usage = out.get("usage") or {}
    tracer.retrieval_results = hits
    tracer.prompt = prompt
    tracer.prompt_tokens = int(usage.get("prompt_tokens") or 0)
    tracer.completion_tokens = int(usage.get("completion_tokens") or 0)
    tracer.answer = out["answer"]

    trace = save_trace(
        connect(),
        dataset_id=dataset_id,
        stages=tracer.stages,
        retrieval_results=tracer.retrieval_results,
        prompt=tracer.prompt,
        prompt_tokens=tracer.prompt_tokens,
        completion_tokens=tracer.completion_tokens,
        answer=tracer.answer,
        retriever=result.retriever,
    )

    return QueryResponse(
        answer=out["answer"],
        retrieved=[
            RetrievedChunk(
                chunk_id=h.get("chunk_id", ""),
                text=h.get("text", ""),
                score=h["score"],
                heading_path=h.get("heading_path") or [],
                page=h.get("page"),
            )
            for h in hits
        ],
        trace_id=trace.id,
        retriever=result.retriever,
    )


_SYSTEM_PROMPT = (
    "You are a careful assistant answering questions from the provided sources. "
    "Cite the chunk ids you used in square brackets, e.g. [c_abc123]. "
    "If the answer isn't in the sources, say you don't know."
)


def _build_prompt(question: str, hits: list[dict]) -> str:
    lines = ["Sources:\n"]
    for h in hits:
        cid = h.get("chunk_id", "?")
        text = h.get("text", "")
        lines.append(f"[{cid}] {text}\n")
    lines.append(f"\nQuestion: {question}")
    return "\n".join(lines)
