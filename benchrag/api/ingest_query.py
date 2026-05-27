"""Dataset-scoped ingestion + query endpoints.

Both endpoints accept ``dataset_id`` as a path parameter. Slice 07
(ADR 0002) makes ingestion content-addressed across the ``(parser,
chunker, embedder)`` tuple. A second ingest of the same tuple reuses
the existing Qdrant collection + IngestionRun row instead of re-running.

Slice 04 introduced the Retriever strategy axis. Ingestion writes both
dense and sparse vectors so any of the four retrievers (dense / bm25 /
hybrid / hybrid_rerank) can run against the same collection. Queries
accept a ``retriever`` field.

Slice 06 introduced the Embedder strategy axis. Slice 07 lifts the
"one embedder per dataset" pin — query-time still needs to know which
embedder a collection was built with, so the query request now accepts
``parser``/``chunker``/``embedder`` (defaulting to the dataset's
latest done IngestionRun) to pick the right collection.
"""

from __future__ import annotations

import functools
import logging
import time
from typing import Callable, Literal

import tiktoken
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from benchrag.chunking import ChunkerRegistry
from benchrag.cost import compute_cost_usd, default_price_table
from benchrag.datasets.service import (
    DatasetNotFoundError,
    get_dataset,
)
from benchrag.documents.service import register_document
from benchrag.embedding import Embedder, EmbedderRegistry, EmbeddingError
from benchrag.embedding.base import parse_embedder_id
from benchrag.generation import (
    GenerationError,
    OllamaGenerationError,
    ProviderRegistry,
    chat,
)
from benchrag.generation.base import parse_generator_id
from benchrag.ingestion.document_processor import parse_pdf
from benchrag.ingestion.runs import (
    collection_name_for_config,
    complete_ingestion_run,
    find_done_run,
    list_runs_for_dataset,
    start_ingestion_run,
)
from benchrag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HashedBM25Encoder,
    HybridRerankRetriever,
    HybridRetriever,
    RetrievalResult,
    Retriever,
)
from benchrag.retrieval.rerank import _Reranker, default_bge_reranker_factory
from benchrag.settings import settings
from benchrag.store.db import connect
from benchrag.traces.service import save_trace
from benchrag.traces.tracer import Tracer
from benchrag.vectorstore import VectorStore, VectorStoreError, VectorStoreRegistry

router = APIRouter(prefix="/datasets")

logger = logging.getLogger(__name__)


DEFAULT_PARSER = "docling"
DEFAULT_VECTOR_STORE = "local_qdrant"


RetrieverName = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


def _default_generator_id() -> str:
    """The fallback generator id, formed from the local Ollama model setting."""
    return f"ollama:{settings.ollama_model}"


def _default_embedder_id() -> str:
    """The fallback embedder id, formed from the local BGE setting."""
    return f"bge:{settings.embedding_model}"


def _default_chunker_id() -> str:
    """The fallback chunker id, formed from the local chunk-size setting."""
    from benchrag.chunking.base import canonical_config_id

    return canonical_config_id(
        "structure", {"target_tokens": settings.chunk_target_tokens}
    )


class IngestRequest(BaseModel):
    path: str = Field(..., description="Absolute path to a PDF on disk")
    parser: str | None = Field(
        default=None,
        description="Parser id (only 'docling' today). Defaults to 'docling'.",
    )
    chunker: str | None = Field(
        default=None,
        description=(
            "Chunker id (e.g. 'structure:{\"target_tokens\":512}'). "
            "Falls back to the slice-01 structure-aware default."
        ),
    )
    embedder: str | None = Field(
        default=None,
        description=(
            "Embedder id (e.g. 'bge:BAAI/bge-small-en-v1.5'). "
            "Falls back to local BGE small."
        ),
    )
    vector_store: str | None = Field(
        default=None,
        description=(
            "Vector store id ('local_qdrant', 'qdrant_cloud', 'pinecone'). "
            "Falls back to local Qdrant."
        ),
    )


class IngestResponse(BaseModel):
    chunks_ingested: int
    collection: str
    parser: str
    chunker: str
    embedder: str
    vector_store: str
    # True when an existing IngestionRun with the same content_hash was
    # reused instead of re-ingesting.
    cached: bool


class QueryRequest(BaseModel):
    question: str
    retriever: RetrieverName = "dense"
    parser: str | None = Field(
        default=None,
        description="Parser id used at ingest time. Defaults to the dataset's latest run.",
    )
    chunker: str | None = Field(
        default=None,
        description="Chunker id used at ingest time. Defaults to the dataset's latest run.",
    )
    embedder: str | None = Field(
        default=None,
        description="Embedder id used at ingest time. Defaults to the dataset's latest run.",
    )
    vector_store: str | None = Field(
        default=None,
        description="Vector store id used at ingest time. Defaults to the dataset's latest run.",
    )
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
    # Slice 16: pointers to the source PDF region so citation hovers
    # can render a cropped image. Both ``None`` for legacy chunks that
    # were ingested before slice 16 — the UI falls back to a textual
    # snippet in that case.
    doc_id: str | None = None
    bbox: list[float] | None = None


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
def _vector_store_registry() -> VectorStoreRegistry:
    return VectorStoreRegistry()


@functools.lru_cache(maxsize=4)
def _vector_store_for_id(vector_store_id: str) -> VectorStore:
    """Lazy-build and cache a VectorStore for a given id.

    Cached per-process so cloud HTTP clients (Pinecone) aren't
    reconstructed on every request. Cache eviction by LRU keeps memory
    bounded — three known providers + headroom is enough today.
    """
    return _vector_store_registry().build(vector_store_id)


@functools.lru_cache(maxsize=1)
def _sparse_encoder() -> HashedBM25Encoder:
    return HashedBM25Encoder()


@functools.lru_cache(maxsize=1)
def _tiktoken_counter():
    enc = tiktoken.get_encoding("cl100k_base")
    return lambda t: len(enc.encode(t))


@functools.lru_cache(maxsize=1)
def _chunker_registry() -> ChunkerRegistry:
    return ChunkerRegistry(token_counter_factory=_tiktoken_counter)


@functools.lru_cache(maxsize=8)
def _chunker_for_id(chunker_id: str):
    return _chunker_registry().build(chunker_id)


def _require_dataset(dataset_id: int):
    try:
        return get_dataset(connect(), dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _build_retriever(
    name: RetrieverName,
    collection: str,
    embedder: Embedder,
    store: VectorStore,
    *,
    reranker_factory: Callable[[], _Reranker] = default_bge_reranker_factory,
) -> Retriever:
    """Construct a Retriever instance for ``name`` against ``collection``.

    The cross-encoder used by ``hybrid_rerank`` is *not* loaded here; the
    factory is passed in and only invoked on the first ``retrieve`` call.
    ``reranker_factory`` lets the caller share a single cross-encoder
    across several ``hybrid_rerank`` invocations (slice 18's
    retrieve_compare endpoint does this).
    """
    encoder = _sparse_encoder()
    dense = DenseRetriever(embedder=embedder, store=store, collection=collection)
    bm25 = BM25Retriever(encoder=encoder, store=store, collection=collection)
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
            model_factory=reranker_factory,
            candidate_k=20,
        )
    raise HTTPException(status_code=400, detail=f"unknown retriever: {name}")


def _resolve_ingest_config(req: IngestRequest) -> tuple[str, str, str, str]:
    """Resolve ``(parser, chunker_id, embedder_id, vector_store_id)`` for an ingest.

    Unset fields fall back to local defaults so a bare
    ``{path: "/x.pdf"}`` body keeps working — the dropdowns in the React
    UI always send the full set.
    """
    parser = req.parser or DEFAULT_PARSER
    chunker_id = req.chunker or _default_chunker_id()
    embedder_id = req.embedder or _default_embedder_id()
    vector_store_id = req.vector_store or DEFAULT_VECTOR_STORE
    return parser, chunker_id, embedder_id, vector_store_id


def _resolve_query_config(
    dataset_id: int, req: QueryRequest
) -> tuple[str, str, str, str]:
    """Resolve which IngestionRun the query should target.

    Priority: explicit request fields > the dataset's most recent done
    run > local defaults. A query against an empty dataset (no done
    runs) falls all the way through to the defaults; the downstream
    collection lookup will then 409 with "no documents ingested yet".
    """
    runs = list_runs_for_dataset(connect(), dataset_id)
    latest_done = next((r for r in reversed(runs) if r.status == "done"), None)
    parser = req.parser or (latest_done.parser if latest_done else DEFAULT_PARSER)
    chunker_id = req.chunker or (
        latest_done.chunker_id if latest_done else _default_chunker_id()
    )
    embedder_id = req.embedder or (
        latest_done.embedder_id if latest_done else _default_embedder_id()
    )
    vector_store_id = req.vector_store or (
        latest_done.vector_store_id if latest_done else DEFAULT_VECTOR_STORE
    )
    return parser, chunker_id, embedder_id, vector_store_id


@router.post("/{dataset_id}/ingest", response_model=IngestResponse)
def ingest(dataset_id: int, req: IngestRequest) -> IngestResponse:
    _require_dataset(dataset_id)
    parser, chunker_id, embedder_id, vector_store_id = _resolve_ingest_config(req)

    try:
        store = _vector_store_for_id(vector_store_id)
    except VectorStoreError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Cache hit? Same (parser, chunker, embedder, vector_store) tuple
    # already done -> reuse the existing collection and skip the parse +
    # chunk + embed work. Issue 21: also verify the collection is still
    # on the live store. If the SQLite row outlived the collection
    # (container wipe, manual drop), fall through to re-ingest so the
    # next /query doesn't 404.
    cached = find_done_run(
        connect(),
        dataset_id=dataset_id,
        parser=parser,
        chunker_id=chunker_id,
        embedder_id=embedder_id,
        vector_store_id=vector_store_id,
    )
    if cached is not None and store.collection_exists(cached.collection_name):
        return IngestResponse(
            chunks_ingested=cached.chunks_ingested,
            collection=cached.collection_name,
            parser=parser,
            chunker=chunker_id,
            embedder=embedder_id,
            vector_store=vector_store_id,
            cached=True,
        )
    if cached is not None:
        logger.warning(
            "ingest cache drift: IngestionRun %d for dataset %d points at "
            "collection %r which is missing from %s; re-ingesting",
            cached.id,
            dataset_id,
            cached.collection_name,
            vector_store_id,
        )

    try:
        embedder = _embedder_for_id(embedder_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except EmbeddingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        chunker = _chunker_for_id(chunker_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    collection = collection_name_for_config(
        dataset_id=dataset_id,
        parser=parser,
        chunker_id=chunker_id,
        embedder_id=embedder_id,
        vector_store_id=vector_store_id,
    )

    run = start_ingestion_run(
        connect(),
        dataset_id=dataset_id,
        parser=parser,
        chunker_id=chunker_id,
        embedder_id=embedder_id,
        vector_store_id=vector_store_id,
    )

    timings: dict[str, float] = {}
    try:
        t0 = time.perf_counter()
        try:
            sections = parse_pdf(req.path)
        except FileNotFoundError:
            raise HTTPException(
                status_code=404, detail=f"file not found: {req.path}"
            ) from None
        timings["parse"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        chunks = chunker.chunk(sections, source_path=req.path)
        timings["chunk"] = (time.perf_counter() - t0) * 1000
        if not chunks:
            raise HTTPException(
                status_code=422, detail="no extractable text in document"
            )

        # Slice 16: register the source PDF in the documents table so the
        # citation-hover endpoint can resolve doc_id -> path on read.
        # Decorate each chunk with the resulting doc_id; the vector store
        # persists it on the payload alongside text + bbox.
        doc_id = register_document(connect(), req.path)
        for c in chunks:
            c.doc_id = doc_id

        store.ensure_collection(collection, embedder.dimension)

        t0 = time.perf_counter()
        dense_vectors = embedder.embed([c.text for c in chunks])
        timings["embed"] = (time.perf_counter() - t0) * 1000

        sparse_vectors = [_sparse_encoder().encode_doc(c.text) for c in chunks]
        store.upsert(
            collection,
            chunks=chunks,
            dense_vectors=dense_vectors,
            sparse_vectors=sparse_vectors,
        )
    except HTTPException:
        # Leave the IngestionRun in 'running'; a retry will create a new row
        # but find_done_run won't pick this one up. Cleanup is out of scope
        # for v1 (see ADR 0002 "garbage collection of orphaned collections").
        raise

    complete_ingestion_run(
        connect(), run.id, timings=timings, chunks_ingested=len(chunks)
    )

    return IngestResponse(
        chunks_ingested=len(chunks),
        collection=collection,
        parser=parser,
        chunker=chunker_id,
        embedder=embedder_id,
        vector_store=vector_store_id,
        cached=False,
    )


@router.post("/{dataset_id}/query", response_model=QueryResponse)
def query(dataset_id: int, req: QueryRequest) -> QueryResponse:
    _require_dataset(dataset_id)
    parser, chunker_id, embedder_id, vector_store_id = _resolve_query_config(
        dataset_id, req
    )
    collection = collection_name_for_config(
        dataset_id=dataset_id,
        parser=parser,
        chunker_id=chunker_id,
        embedder_id=embedder_id,
        vector_store_id=vector_store_id,
    )

    try:
        embedder = _embedder_for_id(embedder_id)
    except (ValueError, EmbeddingError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        store = _vector_store_for_id(vector_store_id)
    except VectorStoreError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tracer = Tracer()
    retriever = _build_retriever(req.retriever, collection, embedder, store)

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

    cost_usd, prices_as_of = _query_cost(
        embedder_id=embedder_id,
        embedder_prompt_tokens=result.prompt_tokens,
        generator_id=out["generator_id"],
        generator_prompt_tokens=out["prompt_tokens"],
        generator_completion_tokens=out["completion_tokens"],
    )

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
        cost_usd=cost_usd,
        prices_as_of=prices_as_of,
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
                doc_id=h.get("doc_id"),
                bbox=h.get("bbox"),
            )
            for h in hits
        ],
        trace_id=trace.id,
        retriever=result.retriever,
        generator=out["generator_id"],
    )


def _query_cost(
    *,
    embedder_id: str,
    embedder_prompt_tokens: int,
    generator_id: str,
    generator_prompt_tokens: int,
    generator_completion_tokens: int,
) -> tuple[float, str]:
    """Convert per-call token counts to USD using the checked-in price table.

    Sums the embedder (query-side) + generator costs. Local backends
    contribute $0. ``prices_as_of`` is the date stamp on the table at
    save time — recorded on the Trace so the UI's disclaimer keeps
    matching the row even after the table is updated.
    """
    table = default_price_table()
    try:
        emb_provider, emb_model = parse_embedder_id(embedder_id)
    except ValueError:
        emb_provider, emb_model = "", ""
    try:
        gen_provider, gen_model = parse_generator_id(generator_id)
    except ValueError:
        gen_provider, gen_model = "", ""
    embed_cost = compute_cost_usd(
        table,
        provider=emb_provider,
        model=emb_model,
        input_tokens=embedder_prompt_tokens,
        output_tokens=0,
    )
    gen_cost = compute_cost_usd(
        table,
        provider=gen_provider,
        model=gen_model,
        input_tokens=generator_prompt_tokens,
        output_tokens=generator_completion_tokens,
    )
    return embed_cost + gen_cost, table.dated_as_of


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


class IngestionRunOut(BaseModel):
    """A single content-addressed ingestion run.

    The UI uses this to render a "Cached" badge on the ingest form when
    the user re-selects a (parser, chunker, embedder, vector_store)
    combination that has already been ingested for this dataset.
    """

    id: int
    parser: str
    chunker: str
    embedder: str
    vector_store: str
    content_hash: str
    collection: str
    status: str
    timings: dict[str, float]
    chunks_ingested: int
    created_at: float


class RetrieveCompareRequest(BaseModel):
    """Body for the slice-18 retrieve_compare endpoint.

    ``retrievers`` selects which ``RetrieverName`` variants to fan the
    same question out to. The four built-ins are the natural default,
    but the caller can pass a subset to skip the heavy ``hybrid_rerank``
    column when iterating quickly.
    """

    question: str
    retrievers: list[RetrieverName] = Field(
        default_factory=lambda: ["dense", "bm25", "hybrid", "hybrid_rerank"]
    )
    parser: str | None = None
    chunker: str | None = None
    embedder: str | None = None
    vector_store: str | None = None


class StageTimingOut(BaseModel):
    stage_name: str
    duration_ms: int


class RetrieveCompareItem(BaseModel):
    retriever: RetrieverName
    hits: list[RetrievedChunk]
    stage_timings: list[StageTimingOut]
    trace_id: int


class RetrieveCompareResponse(BaseModel):
    question: str
    results: list[RetrieveCompareItem]


@router.post(
    "/{dataset_id}/retrieve_compare", response_model=RetrieveCompareResponse
)
def retrieve_compare(
    dataset_id: int, req: RetrieveCompareRequest
) -> RetrieveCompareResponse:
    """Run ``req.question`` against each requested retriever in sequence.

    Each retriever's hits + per-sub-stage timings land on a dedicated
    Trace row (with empty generation fields, since this endpoint is
    retrieval-only by design). The cross-encoder used by
    ``hybrid_rerank`` is shared across all invocations in one request via
    a closure-cached factory — loading it once is the difference between
    "~500ms" and "4× ~500ms" of warm-up per spot-check.
    """
    _require_dataset(dataset_id)
    if not req.retrievers:
        raise HTTPException(status_code=400, detail="retrievers must be non-empty")

    config_req = QueryRequest(
        question=req.question,
        parser=req.parser,
        chunker=req.chunker,
        embedder=req.embedder,
        vector_store=req.vector_store,
    )
    parser, chunker_id, embedder_id, vector_store_id = _resolve_query_config(
        dataset_id, config_req
    )
    collection = collection_name_for_config(
        dataset_id=dataset_id,
        parser=parser,
        chunker_id=chunker_id,
        embedder_id=embedder_id,
        vector_store_id=vector_store_id,
    )

    try:
        embedder = _embedder_for_id(embedder_id)
    except (ValueError, EmbeddingError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        store = _vector_store_for_id(vector_store_id)
    except VectorStoreError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    cached_reranker: dict[str, _Reranker | None] = {"model": None}

    def shared_reranker_factory() -> _Reranker:
        if cached_reranker["model"] is None:
            cached_reranker["model"] = default_bge_reranker_factory()
        return cached_reranker["model"]

    items: list[RetrieveCompareItem] = []
    for name in req.retrievers:
        retriever = _build_retriever(
            name,
            collection,
            embedder,
            store,
            reranker_factory=shared_reranker_factory,
        )
        result: RetrievalResult = retriever.retrieve(
            req.question, k=settings.retrieval_top_k
        )
        hits_dump = [h.model_dump() for h in result.hits]
        stages = [
            {
                "stage_name": t.stage_name,
                "started_at": 0.0,
                "duration_ms": t.duration_ms,
            }
            for t in result.timings
        ]
        trace = save_trace(
            connect(),
            dataset_id=dataset_id,
            stages=stages,
            retrieval_results=hits_dump,
            prompt="",
            prompt_tokens=0,
            completion_tokens=0,
            answer="",
            retriever=result.retriever,
            generator="",
            cost_usd=0.0,
            prices_as_of=default_price_table().dated_as_of,
        )
        items.append(
            RetrieveCompareItem(
                retriever=name,
                hits=[
                    RetrievedChunk(
                        chunk_id=h.get("chunk_id", ""),
                        text=h.get("text", ""),
                        score=h["score"],
                        heading_path=h.get("heading_path") or [],
                        page=h.get("page"),
                        doc_id=h.get("doc_id"),
                        bbox=h.get("bbox"),
                    )
                    for h in hits_dump
                ],
                stage_timings=[
                    StageTimingOut(
                        stage_name=t.stage_name, duration_ms=t.duration_ms
                    )
                    for t in result.timings
                ],
                trace_id=trace.id,
            )
        )

    return RetrieveCompareResponse(question=req.question, results=items)


@router.get("/{dataset_id}/ingestions", response_model=list[IngestionRunOut])
def list_ingestions(dataset_id: int) -> list[IngestionRunOut]:
    _require_dataset(dataset_id)
    runs = list_runs_for_dataset(connect(), dataset_id)
    return [
        IngestionRunOut(
            id=r.id,
            parser=r.parser,
            chunker=r.chunker_id,
            embedder=r.embedder_id,
            vector_store=r.vector_store_id,
            content_hash=r.content_hash,
            collection=r.collection_name,
            status=r.status,
            timings=r.timings,
            chunks_ingested=r.chunks_ingested,
            created_at=r.created_at,
        )
        for r in runs
    ]
