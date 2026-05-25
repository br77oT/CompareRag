"""Hybrid retrieval: RRF fusion of Dense + BM25."""

from __future__ import annotations

from benchrag.retrieval.base import (
    RetrievalResult,
    StageTiming,
    hit_from_payload,
    time_stage,
)
from benchrag.retrieval.bm25 import BM25Retriever
from benchrag.retrieval.dense import DenseRetriever
from benchrag.retrieval.fusion import reciprocal_rank_fuse


class HybridRetriever:
    name = "hybrid"

    def __init__(
        self,
        *,
        dense: DenseRetriever,
        bm25: BM25Retriever,
        candidate_k: int = 20,
        rrf_k_param: int = 60,
    ):
        self.dense = dense
        self.bm25 = bm25
        self.candidate_k = candidate_k
        self.rrf_k_param = rrf_k_param

    def retrieve(self, query: str, k: int) -> RetrievalResult:
        timings: list[StageTiming] = []

        # Over-retrieve from both branches so RRF has material to work with.
        candidate_k = max(self.candidate_k, k)
        dense_result = self.dense.retrieve(query, k=candidate_k)
        bm25_result = self.bm25.retrieve(query, k=candidate_k)

        timings.extend(dense_result.timings)
        timings.extend(bm25_result.timings)

        with time_stage("fuse", timings):
            fused = reciprocal_rank_fuse(
                [
                    [h.model_dump() for h in dense_result.hits],
                    [h.model_dump() for h in bm25_result.hits],
                ],
                k_param=self.rrf_k_param,
            )[:k]

        return RetrievalResult(
            retriever=self.name,
            hits=[hit_from_payload(h) for h in fused],
            timings=timings,
            prompt_tokens=dense_result.prompt_tokens,
        )
