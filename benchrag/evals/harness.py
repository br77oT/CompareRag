"""Eval harness aggregation (slice 09).

The harness is intentionally split in two:

1. :func:`score_samples` — pure aggregation over a list of
   :class:`EvalSample`. Tests use this directly with hand-crafted
   samples and a fake judge.
2. :func:`run_qa_eval` (in :mod:`benchrag.api.evals`) — orchestrates
   the loop over golden QAs by *driving the live pipeline* (retriever
   + generator) and producing the samples to feed into ``score_samples``.

This split keeps the deterministic aggregation logic out of the
HTTP / live-LLM path so the tests stay fast.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from benchrag.evals.judges import (
    judge_answer_relevancy,
    judge_citation_accuracy,
    judge_faithfulness,
)
from benchrag.evals.metrics import mrr, ndcg_at_k, recall_at_k
from benchrag.generation.base import Generator


@dataclass
class EvalSample:
    """One observation: a golden question + what the approach produced.

    ``stage_timings_ms`` captures the per-stage cost of *this* sample's
    query so the harness can compute p50 / p95 across the eval set.
    """

    question: str
    expected_chunk_ids: list[str]
    answer: str
    retrieved_chunks: list[dict]
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    cost_usd: float = 0.0


@dataclass
class EvalScores:
    """Aggregated metrics for one (approach, dimension="qa") run.

    Numeric scores are floats in ``[0, 1]``; ``stage_p50_ms`` /
    ``stage_p95_ms`` are dicts keyed by stage name (so the leaderboard
    can split out "embed_query" / "retrieve" / "generate"). ``judge_model``
    is the ``Generator.generator_id`` the harness used; the leaderboard
    flags rows where it shares a family with the generator under test.
    """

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
    # Slice 14: optional non-QA dimensions. ``None`` when an eval run
    # didn't evaluate that dimension (the slice-09 QA-only path leaves
    # both as None); a float in ``[0, 1]`` otherwise.
    connection_score: float | None = None
    claim_score: float | None = None


def score_samples(samples: list[EvalSample], *, judge: Generator, k: int) -> EvalScores:
    """Aggregate metrics across a list of :class:`EvalSample`.

    Empty input returns a zero-filled :class:`EvalScores` so the caller
    can short-circuit a "no golden data" error path without a special
    case here.
    """
    if not samples:
        return EvalScores(
            sample_count=0,
            recall_at_k=0.0,
            mrr=0.0,
            ndcg_at_k=0.0,
            faithfulness=0.0,
            answer_relevancy=0.0,
            citation_accuracy=0.0,
            stage_p50_ms={},
            stage_p95_ms={},
            total_cost_usd=0.0,
            judge_model=getattr(judge, "generator_id", ""),
            connection_score=None,
            claim_score=None,
        )

    predicted_lists = [
        [c.get("chunk_id", "") for c in s.retrieved_chunks] for s in samples
    ]
    recalls = [
        recall_at_k(p, s.expected_chunk_ids, k=k)
        for p, s in zip(predicted_lists, samples)
    ]
    mrrs = [mrr(p, s.expected_chunk_ids) for p, s in zip(predicted_lists, samples)]
    ndcgs = [
        ndcg_at_k(p, s.expected_chunk_ids, k=k)
        for p, s in zip(predicted_lists, samples)
    ]

    faithfulness_scores: list[float] = []
    relevancy_scores: list[float] = []
    citation_scores: list[float] = []
    for s in samples:
        faithfulness_scores.append(
            judge_faithfulness(
                answer=s.answer, chunks=s.retrieved_chunks, generator=judge
            ).score
        )
        relevancy_scores.append(
            judge_answer_relevancy(
                question=s.question, answer=s.answer, generator=judge
            ).score
        )
        citation_scores.append(
            judge_citation_accuracy(
                answer=s.answer, chunks=s.retrieved_chunks, generator=judge
            ).score
        )

    stage_names: set[str] = set()
    for s in samples:
        stage_names.update(s.stage_timings_ms)
    p50: dict[str, float] = {}
    p95: dict[str, float] = {}
    for name in sorted(stage_names):
        values = [s.stage_timings_ms.get(name, 0.0) for s in samples]
        p50[name] = _percentile(values, 50)
        p95[name] = _percentile(values, 95)

    return EvalScores(
        sample_count=len(samples),
        recall_at_k=_mean(recalls),
        mrr=_mean(mrrs),
        ndcg_at_k=_mean(ndcgs),
        faithfulness=_mean(faithfulness_scores),
        answer_relevancy=_mean(relevancy_scores),
        citation_accuracy=_mean(citation_scores),
        stage_p50_ms=p50,
        stage_p95_ms=p95,
        total_cost_usd=sum(s.cost_usd for s in samples),
        judge_model=getattr(judge, "generator_id", ""),
    )


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile, robust to single-element inputs.

    ``statistics.quantiles`` requires len >= 2, which doesn't match the
    "eval has one sample" smoke-test case. The nearest-rank definition
    (``rank = ceil(P/100 * N)``) collapses cleanly to the only value
    when ``N == 1`` and matches the conventional p50 ≈ lower-median,
    p95 ≈ near-max behaviour for small N.
    """
    if not values:
        return 0.0
    sorted_values = sorted(values)
    rank = max(1, math.ceil(pct / 100.0 * len(sorted_values)))
    return float(sorted_values[rank - 1])
