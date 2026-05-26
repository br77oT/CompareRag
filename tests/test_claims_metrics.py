"""Pure-function tests for the claim metric (slice 14).

- ``stance_accuracy`` — exact match against ``expected_stance``,
  averaged over the golden set.
- ``evidence_recall`` — |pred_chunks ∩ expected_chunks| / |expected_chunks|,
  averaged.
- ``evidence_label_accuracy`` — among chunks present in both predicted
  and expected, fraction with matching label.
- Composite ``claim_score = stance_accuracy × evidence_recall ×
  evidence_label_accuracy``.
"""

from __future__ import annotations

from benchrag.claims.golden import GoldenClaim, GoldenEvidence
from benchrag.claims.metrics import (
    ClaimMetricResult,
    score_claim_predictions,
)
from benchrag.claims.models import (
    ClaimEvidence,
    ClaimVerdict,
    EvidenceLabel,
    Stance,
)


def _golden(claim_id: str, *, stance: Stance, evidence: list[GoldenEvidence], claim: str = "x") -> GoldenClaim:
    return GoldenClaim(id=claim_id, claim=claim, expected_stance=stance, expected_evidence=evidence)


def _verdict(stance: Stance, evidence: list[ClaimEvidence], claim: str = "x") -> ClaimVerdict:
    return ClaimVerdict(
        claim=claim, stance=stance, confidence=0.5, rationale="", evidence=evidence
    )


def test_perfect_predictions_give_score_one():
    golden = [
        _golden(
            "c1",
            stance=Stance.REFUTED,
            evidence=[
                GoldenEvidence(chunk_id="c_55", label=EvidenceLabel.REFUTE),
                GoldenEvidence(chunk_id="c_66", label=EvidenceLabel.NEUTRAL),
            ],
        )
    ]
    predictions = {
        "c1": _verdict(
            Stance.REFUTED,
            [
                ClaimEvidence(chunk_id="c_55", quote="", label=EvidenceLabel.REFUTE),
                ClaimEvidence(chunk_id="c_66", quote="", label=EvidenceLabel.NEUTRAL),
            ],
        )
    }
    out = score_claim_predictions(predictions, golden)
    assert isinstance(out, ClaimMetricResult)
    assert out.stance_accuracy == 1.0
    assert out.evidence_recall == 1.0
    assert out.evidence_label_accuracy == 1.0
    assert out.claim_score == 1.0


def test_wrong_stance_zeros_composite_even_when_evidence_perfect():
    golden = [
        _golden(
            "c1",
            stance=Stance.REFUTED,
            evidence=[GoldenEvidence(chunk_id="c_1", label=EvidenceLabel.REFUTE)],
        )
    ]
    predictions = {
        "c1": _verdict(
            Stance.SUPPORTED,  # wrong
            [ClaimEvidence(chunk_id="c_1", quote="", label=EvidenceLabel.REFUTE)],
        )
    }
    out = score_claim_predictions(predictions, golden)
    assert out.stance_accuracy == 0.0
    # 1.0 * 0 * 1.0 = 0
    assert out.claim_score == 0.0


def test_partial_evidence_recall_averages_per_claim():
    golden = [
        _golden(
            "c1",
            stance=Stance.SUPPORTED,
            evidence=[
                GoldenEvidence(chunk_id="c_1", label=EvidenceLabel.SUPPORT),
                GoldenEvidence(chunk_id="c_2", label=EvidenceLabel.SUPPORT),
            ],
        )
    ]
    predictions = {
        "c1": _verdict(
            Stance.SUPPORTED,
            [ClaimEvidence(chunk_id="c_1", quote="", label=EvidenceLabel.SUPPORT)],
        )
    }
    out = score_claim_predictions(predictions, golden)
    assert out.evidence_recall == 0.5
    # label accuracy on the overlap (c_1) -> 1.0
    assert out.evidence_label_accuracy == 1.0
    # 1.0 * 0.5 * 1.0 = 0.5
    assert out.claim_score == 0.5


def test_label_accuracy_drops_when_labels_disagree():
    golden = [
        _golden(
            "c1",
            stance=Stance.MIXED,
            evidence=[
                GoldenEvidence(chunk_id="c_1", label=EvidenceLabel.SUPPORT),
                GoldenEvidence(chunk_id="c_2", label=EvidenceLabel.REFUTE),
            ],
        )
    ]
    predictions = {
        "c1": _verdict(
            Stance.MIXED,
            [
                ClaimEvidence(chunk_id="c_1", quote="", label=EvidenceLabel.SUPPORT),  # match
                ClaimEvidence(chunk_id="c_2", quote="", label=EvidenceLabel.NEUTRAL),   # disagree
            ],
        )
    }
    out = score_claim_predictions(predictions, golden)
    assert out.evidence_label_accuracy == 0.5
    assert out.evidence_recall == 1.0
    # 1.0 * 1.0 * 0.5 = 0.5
    assert out.claim_score == 0.5


def test_missing_prediction_treated_as_wrong():
    golden = [
        _golden(
            "c1",
            stance=Stance.SUPPORTED,
            evidence=[GoldenEvidence(chunk_id="c_1", label=EvidenceLabel.SUPPORT)],
        )
    ]
    out = score_claim_predictions({}, golden)
    assert out.stance_accuracy == 0.0
    assert out.evidence_recall == 0.0
    assert out.claim_score == 0.0


def test_no_golden_returns_zero():
    out = score_claim_predictions({}, [])
    assert out.claim_score == 0.0


def test_empty_expected_evidence_is_recall_one_per_claim():
    # A claim with no expected evidence (e.g. "no_evidence" stance) still
    # gets credit for stance match — recall is vacuous so we treat it as 1.0.
    golden = [
        _golden(
            "c1",
            stance=Stance.NO_EVIDENCE,
            evidence=[],
        )
    ]
    predictions = {"c1": _verdict(Stance.NO_EVIDENCE, [])}
    out = score_claim_predictions(predictions, golden)
    assert out.stance_accuracy == 1.0
    assert out.evidence_recall == 1.0
    # label_accuracy: vacuous (no overlap) -> 1.0 by convention
    assert out.evidence_label_accuracy == 1.0
    assert out.claim_score == 1.0


def test_averages_across_multiple_claims():
    # Two claims: one perfect, one wrong stance.
    golden = [
        _golden("c1", stance=Stance.SUPPORTED, evidence=[GoldenEvidence(chunk_id="c_1", label=EvidenceLabel.SUPPORT)]),
        _golden("c2", stance=Stance.REFUTED, evidence=[GoldenEvidence(chunk_id="c_2", label=EvidenceLabel.REFUTE)]),
    ]
    predictions = {
        "c1": _verdict(Stance.SUPPORTED, [ClaimEvidence(chunk_id="c_1", quote="", label=EvidenceLabel.SUPPORT)]),
        "c2": _verdict(Stance.SUPPORTED, [ClaimEvidence(chunk_id="c_2", quote="", label=EvidenceLabel.REFUTE)]),
    }
    out = score_claim_predictions(predictions, golden)
    # stance: (1 + 0)/2 = 0.5
    assert out.stance_accuracy == 0.5
    # recall: both claims hit their expected chunk -> 1.0
    assert out.evidence_recall == 1.0
    # label_accuracy: both claims' overlapping chunk had matching label -> 1.0
    assert out.evidence_label_accuracy == 1.0
    # 0.5 * 1.0 * 1.0 = 0.5
    assert out.claim_score == 0.5
