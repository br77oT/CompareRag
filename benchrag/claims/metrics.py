"""Claim-metric implementation (slice 14).

Three per-claim sub-metrics averaged across the golden set, composed
multiplicatively into ``claim_score``:

- ``stance_accuracy`` — exact match against ``GoldenClaim.expected_stance``,
  0 or 1 per claim.
- ``evidence_recall`` — fraction of golden chunk ids the predicted
  evidence covers, per claim.
- ``evidence_label_accuracy`` — among chunks present in both predicted
  and golden, the fraction with matching labels, per claim. A claim
  with no overlap is vacuously 1.0 (we don't want a "free" 0 when the
  predicted evidence missed entirely; that's already captured by
  evidence_recall == 0).

A missing prediction for a golden claim is treated as a wrong stance
with empty evidence — 0 across the board.
"""

from __future__ import annotations

from dataclasses import dataclass

from benchrag.claims.golden import GoldenClaim
from benchrag.claims.models import ClaimVerdict


@dataclass(frozen=True)
class ClaimMetricResult:
    """The aggregated claim metric for one (predictions, goldens) pair."""

    stance_accuracy: float
    evidence_recall: float
    evidence_label_accuracy: float
    claim_score: float


def _per_claim_evidence_recall(predicted: ClaimVerdict | None, golden: GoldenClaim) -> float:
    expected = {e.chunk_id for e in golden.expected_evidence}
    if not expected:
        return 1.0
    if predicted is None:
        return 0.0
    pred = {e.chunk_id for e in predicted.evidence}
    return len(pred & expected) / len(expected)


def _per_claim_label_accuracy(predicted: ClaimVerdict | None, golden: GoldenClaim) -> float:
    if predicted is None:
        return 1.0  # vacuous — no overlap because no prediction
    pred_by_id = {e.chunk_id: e.label for e in predicted.evidence}
    overlap_labels = []
    for ge in golden.expected_evidence:
        if ge.chunk_id in pred_by_id:
            overlap_labels.append(1.0 if pred_by_id[ge.chunk_id] == ge.label else 0.0)
    if not overlap_labels:
        return 1.0
    return sum(overlap_labels) / len(overlap_labels)


def score_claim_predictions(
    predictions: dict[str, ClaimVerdict],
    goldens: list[GoldenClaim],
) -> ClaimMetricResult:
    """Aggregate the three sub-metrics across a list of goldens."""
    if not goldens:
        return ClaimMetricResult(
            stance_accuracy=0.0,
            evidence_recall=0.0,
            evidence_label_accuracy=0.0,
            claim_score=0.0,
        )

    stance_scores: list[float] = []
    recall_scores: list[float] = []
    label_scores: list[float] = []
    for g in goldens:
        pred = predictions.get(g.id)
        stance_scores.append(
            1.0 if pred is not None and pred.stance == g.expected_stance else 0.0
        )
        recall_scores.append(_per_claim_evidence_recall(pred, g))
        label_scores.append(_per_claim_label_accuracy(pred, g))

    stance_accuracy = sum(stance_scores) / len(stance_scores)
    evidence_recall = sum(recall_scores) / len(recall_scores)
    evidence_label_accuracy = sum(label_scores) / len(label_scores)
    return ClaimMetricResult(
        stance_accuracy=stance_accuracy,
        evidence_recall=evidence_recall,
        evidence_label_accuracy=evidence_label_accuracy,
        claim_score=stance_accuracy * evidence_recall * evidence_label_accuracy,
    )
