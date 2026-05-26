"""Deterministic retrieval metrics (slice 09).

Three pure functions that operate on chunk-id lists:

- :func:`recall_at_k` — set-intersection over the top-``k`` predictions.
- :func:`mrr` — reciprocal rank of the *first* matched expected chunk.
- :func:`ndcg_at_k` — binary-relevance NDCG with the standard
  ``rel / log2(rank + 1)`` discount.

By convention, an empty ``expected`` list scores 1.0 on recall and nDCG
(nothing to miss) and 0.0 on MRR (no expected position to find).
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def recall_at_k(predicted: Sequence[str], expected: Sequence[str], *, k: int) -> float:
    """``|set(predicted[:k]) ∩ set(expected)| / |set(expected)|``."""
    expected_set = set(expected)
    if not expected_set:
        return 1.0
    top_k = set(predicted[:k])
    return len(top_k & expected_set) / len(expected_set)


def mrr(predicted: Sequence[str], expected: Sequence[str]) -> float:
    """Reciprocal rank of the first ``expected`` chunk in ``predicted``.

    ``0.0`` when no expected chunk appears anywhere in ``predicted``.
    """
    expected_set = set(expected)
    for rank, chunk_id in enumerate(predicted, start=1):
        if chunk_id in expected_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(predicted: Sequence[str], expected: Sequence[str], *, k: int) -> float:
    """Binary-relevance NDCG cut off at rank ``k``.

    ``rel_i = 1`` if ``predicted[i]`` is in ``expected``, else 0. The ideal
    ranking has every expected chunk at the top of the cutoff (up to
    ``min(k, |expected|)`` of them).
    """
    expected_set = set(expected)
    if not expected_set:
        return 1.0
    dcg = 0.0
    for i, chunk_id in enumerate(predicted[:k]):
        if chunk_id in expected_set:
            dcg += 1.0 / math.log2(i + 2)
    ideal_hits = min(k, len(expected_set))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    if idcg == 0:
        return 0.0
    return dcg / idcg
