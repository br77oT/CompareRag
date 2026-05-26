"""Reciprocal Rank Fusion — pure function, no side effects, easy to test."""

from __future__ import annotations

from typing import Any, Iterable


def reciprocal_rank_fuse(
    rankings: Iterable[list[dict[str, Any]]],
    *,
    k_param: int = 60,
) -> list[dict[str, Any]]:
    """Blend multiple ranked lists by RRF.

    For each hit at rank ``r`` (0-indexed) in any list, accumulate
    ``1 / (k_param + r + 1)`` into that hit's fused score. Ties broken by
    insertion order. Returns the fused list sorted by descending score; each
    output hit's ``score`` is the fused RRF score, and the chunk payload
    (text / heading_path / page) is preserved from the first occurrence.
    """
    accum: dict[str, dict[str, Any]] = {}
    insertion_order: dict[str, int] = {}
    order_counter = 0

    for ranked in rankings:
        for rank, hit in enumerate(ranked):
            cid = hit.get("chunk_id")
            if cid is None:
                continue
            rrf = 1.0 / (k_param + rank + 1)
            if cid not in accum:
                accum[cid] = {
                    "chunk_id": cid,
                    "text": hit.get("text", ""),
                    "heading_path": hit.get("heading_path") or [],
                    "page": hit.get("page"),
                    "doc_id": hit.get("doc_id"),
                    "bbox": hit.get("bbox"),
                    "score": 0.0,
                }
                insertion_order[cid] = order_counter
                order_counter += 1
            accum[cid]["score"] += rrf

    fused = list(accum.values())
    fused.sort(key=lambda h: (-h["score"], insertion_order[h["chunk_id"]]))
    return fused
