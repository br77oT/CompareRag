"""Dataset-scoped ingestion + query endpoints.

Both endpoints accept ``dataset_id`` as a path parameter. Slice 02 maps a
dataset 1:1 to a Qdrant collection; slice 07 generalises this to
content-addressed collections across the (parser, chunker, embedder) tuple.

Slice 04 introduces the Retriever strategy axis. Ingestion now writes both
dense and sparse vectors so any of the four retrievers (dense / bm25 /
hybrid / hybrid_rerank) can run against the same collection. Queries accept
a ``retriever`` field.

Slice 06 introduces the Embedder strategy axis. Ingestion takes an
``embedder`` parameter; the first successful ingest pins the dataset to
that embedder so query-time embedding matches. ``EmbedderRegistry`` builds
concrete embedders; missing cloud keys fail closed with a structured 400.
"""

from __future__ import annotations

import functools
from typing import Literal

import tiktoken
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from benchrag.datasets.service import (
    DatasetNotFoundError,
    EmbedderMismatchError,
    collection_name_for,
    get_dataset,
    set_dataset_embedder,
)
from benchrag.embedding import Embedder, EmbedderRegistry, EmbeddingError
from benchrag.generation import (
    GenerationError,
    OllamaGenerationError,
    ProviderRegistry,
    chat,
)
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


def _default_generator_id() -> str:
    """The fallback generator id, formed from the local Ollama model setting."""
    return f"ollama:{settings.ollama_model}"


def _default_embedder_id() -> str:
    """The fallback embedder id, formed from the local BGE setting."""
    return f"bge:{settings.embedding_model}"


class IngestRequest(BaseModel):
    path: str = Field(..., description="Absolute path to a PDF on disk")
    embedder: str | None = Field(
        default=None,
        description=(
            "Embedder id (e.g. 'bge:BAAI/bge-small-en-v1.5'). "
            "Pinned to the dataset on first ingest."
        ),
    )


class IngestResponse(BaseModel):
    chunks_ingested: int
    collection: str
    embedder: str


class QueryRequest(BaseModel):
    question: str
    retriever: RetrieverName = "dense"
    generator: str | None = Field(
        default=None,
        description="Generator id (e.g. 'ollama:qwen2.5:7b-instruct'). Falls back to local Ollama.",
    )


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
    generator: str


@functools.lru_cache(maxsize=8)
def _embedder_for_id(embedder_id: str) -> Embedder:
    """Lazy-build and cache an Embedder for a given id.

    Cached across requests so the BGE sentence-transformers model is loaded
    once. Cloud embedders are cheap to construct but caching keeps the API
    shape uniform.
    """
    return _embedder_registry().build(embedder_id)


@functools.lru_cache(maxsize=1)
def _embedder_registry() -> EmbedderRegistry:
    return EmbedderRegistry()


@functools.lru_cache(maxsize=1)
def _provider_registry() -> ProviderRegistry:
    return ProviderRegistry()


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


def _require_dataset(dataset_id: int):
    try:
        return get_dataset(connect(), dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _build_retriever(name: RetrieverName, collection: str, embedder: Embedder) -> Retriever:
    """Construct a Retriever instance for ``name`` against ``collection``.

    The cross-encoder used by ``hybrid_rerank`` is *not* loaded here; the
    factory is passed in and only invoked on the first ``retrieve`` call.
    """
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


def _resolve_ingest_embedder_id(dataset, requested: str | None) -> str:
    """Decide which embedder id this ingest should use.

    Priority: explicit request > dataset's existing pin > default. Mismatch
    against the existing pin is enforced at write time via
    :func:`set_dataset_embedder`.
    """
    if requested:
        return requested
    if dataset.embedder:
        return dataset.embedder
    return _default_embedder_id()


@router.post("/{dataset_id}/ingest", response_model=IngestResponse)
def ingest(dataset_id: int, req: IngestRequest) -> IngestResponse:
    dataset = _require_dataset(dataset_id)
    collection = collection_name_for(dataset_id)

    embedder_id = _resolve_ingest_embedder_id(dataset, req.embedder)

    try:
        embedder = _embedder_for_id(embedder_id)
    except ValueError as exc:
        # parse_embedder_id rejected an unknown provider or malformed id.
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except EmbeddingError as exc:
        # Missing API key, etc.
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        sections = parse_pdf(req.path)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"file not found: {req.path}") from None

    chunks = _chunker().chunk(sections, source_path=req.path)
    if not chunks:
        raise HTTPException(status_code=422, detail="no extractable text in document")

    try:
        set_dataset_embedder(connect(), dataset_id, embedder_id)
    except EmbedderMismatchError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    qdrant.ensure_collection(collection, embedder.dimension)
    dense_vectors = embedder.embed([c.text for c in chunks])
    sparse_vectors = [_sparse_encoder().encode_doc(c.text) for c in chunks]
    qdrant.upsert_chunks(collection, chunks, dense_vectors, sparse_vectors)

    return IngestResponse(
        chunks_ingested=len(chunks),
        collection=collection,
        embedder=embedder_id,
    )


@router.post("/{dataset_id}/query", response_model=QueryResponse)
def query(dataset_id: int, req: QueryRequest) -> QueryResponse:
    dataset = _require_dataset(dataset_id)
    collection = collection_name_for(dataset_id)

    # Query-time embedding must match ingest-time embedding. If nothing has
    # been ingested yet the default is fine — the query will 409 anyway.
    embedder_id = dataset.embedder or _default_embedder_id()
    try:
        embedder = _embedder_for_id(embedder_id)
    except (ValueError, EmbeddingError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tracer = Tracer()
    retriever = _build_retriever(req.retriever, collection, embedder)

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

    generator_id = req.generator or _default_generator_id()
    prompt = _build_prompt(req.question, hits)
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    try:
        with tracer.stage("generate"):
            out = _generate(generator_id, messages)
    except OllamaGenerationError as exc:
        # Distinguish missing-model (502 is misleading; the operator can fix
        # this themselves) from real Ollama HTTP failures.
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        # parse_generator_id raised — unknown provider / malformed id.
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GenerationError as exc:
        # Cloud generator builds (missing key) and HTTP failures end up here.
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tracer.retrieval_results = hits
    tracer.prompt = prompt
    tracer.prompt_tokens = out["prompt_tokens"]
    tracer.completion_tokens = out["completion_tokens"]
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
        generator=out["generator_id"],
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
        generator=out["generator_id"],
    )


def _generate(generator_id: str, messages: list[dict]) -> dict:
    """Route ``messages`` to the right Generator and return a dict.

    Returns ``{"answer", "prompt_tokens", "completion_tokens", "generator_id"}``.
    The "ollama:<default>" path delegates to the slice-01 ``chat`` helper so
    existing tests that monkeypatch ``ingest_query.chat`` keep working; other
    generator ids go through the :class:`ProviderRegistry`.
    """
    if generator_id == _default_generator_id():
        out = chat(messages)
        usage = out.get("usage") or {}
        return {
            "answer": out["answer"],
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "generator_id": f"ollama:{out.get('model', settings.ollama_model)}",
        }
    gen = _provider_registry().build(generator_id)
    resp = gen.chat(messages)
    return {
        "answer": resp.answer,
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "generator_id": resp.generator_id,
    }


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
