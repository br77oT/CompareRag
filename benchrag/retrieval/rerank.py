"""HybridRerank: Hybrid over-retrieves; a BGE cross-encoder reranks.

The cross-encoder is heavy (hundreds of MB) and slow to load. It is
instantiated lazily through a ``model_factory`` callable on the first
``retrieve`` call, then cached for the lifetime of the retriever.
"""

from __future__ import annotations

from typing import Callable, Protocol

from benchrag.retrieval.base import (
    Hit,
    RetrievalResult,
    StageTiming,
    time_stage,
)
from benchrag.retrieval.hybrid import HybridRetriever


class _Reranker(Protocol):
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]: ...


class HybridRerankRetriever:
    name = "hybrid_rerank"

    def __init__(
        self,
        *,
        hybrid: HybridRetriever,
        model_factory: Callable[[], _Reranker],
        candidate_k: int = 20,
    ):
        self.hybrid = hybrid
        self._model_factory = model_factory
        self.candidate_k = candidate_k
        self._model: _Reranker | None = None

    def _get_model(self) -> _Reranker:
        if self._model is None:
            self._model = self._model_factory()
        return self._model

    def retrieve(self, query: str, k: int) -> RetrievalResult:
        candidate_k = max(self.candidate_k, k)
        hybrid_result = self.hybrid.retrieve(query, k=candidate_k)

        timings: list[StageTiming] = list(hybrid_result.timings)

        with time_stage("rerank", timings):
            model = self._get_model()
            scores = model.predict([(query, h.text) for h in hybrid_result.hits])
            scored = list(zip(hybrid_result.hits, scores, strict=True))
            scored.sort(key=lambda x: -float(x[1]))
            top = scored[:k]

        hits = [
            Hit(
                chunk_id=h.chunk_id,
                text=h.text,
                score=float(s),
                heading_path=h.heading_path,
                page=h.page,
                doc_id=h.doc_id,
                bbox=h.bbox,
            )
            for h, s in top
        ]
        return RetrievalResult(
            retriever=self.name,
            hits=hits,
            timings=timings,
            prompt_tokens=hybrid_result.prompt_tokens,
        )


def default_bge_reranker_factory() -> _Reranker:
    """Build the production cross-encoder. Imported only when first invoked."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder("BAAI/bge-reranker-base")
