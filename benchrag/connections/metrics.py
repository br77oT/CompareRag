"""Connection-metric implementation (slice 14).

The metric reduces a :class:`ConnectionReport` against a list of
:class:`GoldenConnection` entries to a single composite score on
``[0, 1]``. Stages:

1. Flatten the goldens into a list of expected links (each entry can
   carry multiple ``expected_links``).
2. Match predicted links to expected links by maximum Jaccard overlap
   of chunk-id sets, rejecting pairs with Jaccard < 0.5.
3. For each matched pair, ask the judge LLM whether the predicted
   ``claim`` faithfully summarises the same relationship as the
   golden ``claim_summary`` and pull a 0..1 quality score.
4. Compose: ``connection_score = F1 × mean(claim_quality_for_matched_links)``.

The matching is greedy on max Jaccard with no double-assignment of
goldens. This is the "Hungarian-style" simplification called out in
the ticket — the operator-facing semantics ("each prediction maps to
its best golden, each golden can match at most one prediction") matter
more than the formal-optimal assignment, and a small-N greedy is
easier to reason about than a true Hungarian solve.
"""

from __future__ import annotations

from dataclasses import dataclass

from benchrag.connections.golden import GoldenConnection, GoldenLink
from benchrag.connections.models import ConnectionReport, Link
from benchrag.evals.judges import parse_judge_json
from benchrag.generation.base import Generator

JACCARD_THRESHOLD = 0.5


@dataclass(frozen=True)
class ConnectionMetricResult:
    """The aggregated connection metric for one (report, golden-set) pair."""

    matched: int
    total_predicted: int
    total_golden: int
    precision: float
    recall: float
    f1: float
    mean_claim_quality: float
    connection_score: float


def jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity of two chunk-id sets.

    Two empty sets return 1.0 by convention — they don't disagree on
    anything. An empty set against a non-empty one is 0.0.
    """
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _link_chunks(link: Link | GoldenLink) -> set[str]:
    if isinstance(link, Link):
        return {e.chunk_id for e in link.evidence}
    return set(link.expected_chunk_ids)


def _flatten_goldens(goldens: list[GoldenConnection]) -> list[GoldenLink]:
    flat: list[GoldenLink] = []
    for g in goldens:
        flat.extend(g.expected_links)
    return flat


def match_predicted_to_golden(
    predicted: list[Link], golden_links: list[GoldenLink]
) -> list[tuple[int, int]]:
    """Greedy max-Jaccard matching of predicted indices to golden indices.

    Returns a list of ``(pred_idx, golden_idx)`` pairs where
    ``jaccard(predicted_chunks, golden_chunks) >= JACCARD_THRESHOLD``.
    Each golden index appears at most once.
    """
    assigned: set[int] = set()
    matches: list[tuple[int, int]] = []
    for pi, p in enumerate(predicted):
        p_chunks = _link_chunks(p)
        best_idx = -1
        best_score = JACCARD_THRESHOLD - 1e-9  # anything below threshold doesn't count
        for gi, g in enumerate(golden_links):
            if gi in assigned:
                continue
            score = jaccard(p_chunks, _link_chunks(g))
            if score >= JACCARD_THRESHOLD and score > best_score:
                best_score = score
                best_idx = gi
        if best_idx >= 0:
            assigned.add(best_idx)
            matches.append((pi, best_idx))
    return matches


_JUDGE_SYSTEM = (
    "You are a strict evaluator. Respond with a single JSON object containing "
    'a numeric "score" field in [0, 1]. Do not include any text outside the JSON.'
)


def _claim_quality_score(
    *,
    predicted_claim: str,
    golden_summary: str,
    judge: Generator,
) -> float:
    prompt = (
        "You are scoring whether a predicted claim faithfully summarises the "
        "same relationship as the reference summary. "
        'Return JSON: {"score": 0.0-1.0, "rationale": "..."}. '
        "1.0 = same relationship in different words; 0.0 = unrelated.\n\n"
        f"Reference summary: {golden_summary}\n\n"
        f"Predicted claim: {predicted_claim}"
    )
    messages = [
        {"role": "system", "content": _JUDGE_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    resp = judge.chat(messages)
    score, _ = parse_judge_json(resp.answer)
    return score


def score_connection_predictions(
    report: ConnectionReport,
    goldens: list[GoldenConnection],
    *,
    judge: Generator,
) -> ConnectionMetricResult:
    """Compute the composite connection metric for one report+goldens pair."""
    golden_links = _flatten_goldens(goldens)
    total_predicted = len(report.links)
    total_golden = len(golden_links)

    if total_golden == 0:
        # Nothing to match against -> the metric is undefined; we return 0
        # without touching the judge so the eval row still has a valid float.
        return ConnectionMetricResult(
            matched=0,
            total_predicted=total_predicted,
            total_golden=0,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            mean_claim_quality=0.0,
            connection_score=0.0,
        )

    matches = match_predicted_to_golden(report.links, golden_links)
    matched = len(matches)

    precision = matched / total_predicted if total_predicted > 0 else 0.0
    recall = matched / total_golden if total_golden > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    if matched == 0:
        return ConnectionMetricResult(
            matched=0,
            total_predicted=total_predicted,
            total_golden=total_golden,
            precision=precision,
            recall=recall,
            f1=f1,
            mean_claim_quality=0.0,
            connection_score=0.0,
        )

    qualities: list[float] = []
    for pi, gi in matches:
        qualities.append(
            _claim_quality_score(
                predicted_claim=report.links[pi].claim,
                golden_summary=golden_links[gi].claim_summary,
                judge=judge,
            )
        )
    mean_quality = sum(qualities) / len(qualities)

    return ConnectionMetricResult(
        matched=matched,
        total_predicted=total_predicted,
        total_golden=total_golden,
        precision=precision,
        recall=recall,
        f1=f1,
        mean_claim_quality=mean_quality,
        connection_score=f1 * mean_quality,
    )
