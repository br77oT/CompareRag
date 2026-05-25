"""Walking-skeleton router: ``POST /ingest`` and ``POST /query``.

Subsequent slices replace this with per-resource routers (datasets, sweeps,
traces) and remove the hardcoded single-collection assumption.
"""

from __future__ import annotations

import functools

import tiktoken
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from benchrag.embedding.bge import BGEEmbedder
from benchrag.generation.ollama import OllamaGenerationError, chat
from benchrag.ingestion.chunker import StructureAwareChunker
from benchrag.ingestion.document_processor import parse_pdf
from benchrag.settings import settings
from benchrag.store import qdrant

router = APIRouter()


class IngestRequest(BaseModel):
    path: str = Field(..., description="Absolute path to a PDF on disk")


class IngestResponse(BaseModel):
    chunks_ingested: int
    collection: str


class QueryRequest(BaseModel):
    question: str


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    score: float
    heading_path: list[str] = []
    page: int | None = None


class QueryResponse(BaseModel):
    answer: str
    retrieved: list[RetrievedChunk]


@functools.lru_cache(maxsize=1)
def _embedder() -> BGEEmbedder:
    return BGEEmbedder(settings.embedding_model)


@functools.lru_cache(maxsize=1)
def _chunker() -> StructureAwareChunker:
    enc = tiktoken.get_encoding("cl100k_base")
    return StructureAwareChunker(
        target_tokens=settings.chunk_target_tokens,
        token_counter=lambda t: len(enc.encode(t)),
    )


@router.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest) -> IngestResponse:
    try:
        sections = parse_pdf(req.path)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"file not found: {req.path}") from None

    chunks = _chunker().chunk(sections, source_path=req.path)
    if not chunks:
        raise HTTPException(status_code=422, detail="no extractable text in document")

    embedder = _embedder()
    qdrant.ensure_collection(settings.collection, embedder.dimension)
    vectors = embedder.embed([c.text for c in chunks])
    qdrant.upsert_chunks(settings.collection, chunks, vectors)

    return IngestResponse(chunks_ingested=len(chunks), collection=settings.collection)


@router.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    embedder = _embedder()
    qvec = embedder.embed([req.question])[0]
    hits = qdrant.search_dense(settings.collection, qvec, k=settings.retrieval_top_k)
    if not hits:
        raise HTTPException(status_code=409, detail="no documents ingested yet")

    prompt = _build_prompt(req.question, hits)
    try:
        out = chat(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
        )
    except OllamaGenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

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
