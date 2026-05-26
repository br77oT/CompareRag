"""Pure-function tests for the connection metric (slice 14).

The metric pairs predicted links against golden links by max Jaccard
overlap on chunk-id sets, requires Jaccard >= 0.5 to count a match,
asks an LLM judge to score each matched pair's claim quality 0..1,
then composes F1 × mean(claim_quality_for_matched_links). The tests
exercise the deterministic pieces; the judge call is faked.
"""

from __future__ import annotations

from typing import Any

from benchrag.connections.golden import GoldenConnection, GoldenLink
from benchrag.connections.metrics import (
    ConnectionMetricResult,
    jaccard,
    match_predicted_to_golden,
    score_connection_predictions,
)
from benchrag.connections.models import ConnectionReport, Evidence, Link
from benchrag.generation.base import GeneratedResponse


class _FakeJudge:
    generator_id = "ollama:fake-judge"

    def __init__(self, answers: list[str]):
        self._answers = list(answers)
        self.calls: list[list[dict]] = []

    def chat(self, messages, **_: Any) -> GeneratedResponse:
        self.calls.append(messages)
        if not self._answers:
            raise AssertionError("FakeJudge ran out of canned answers")
        return GeneratedResponse(
            answer=self._answers.pop(0),
            model="fake",
            generator_id=self.generator_id,
        )


# ---------------------------------------------------------------- jaccard


def test_jaccard_identical_sets_is_one():
    assert jaccard({"a", "b"}, {"a", "b"}) == 1.0


def test_jaccard_disjoint_sets_is_zero():
    assert jaccard({"a"}, {"b"}) == 0.0


def test_jaccard_partial_overlap():
    # {a,b} ∩ {b,c} = {b}; ∪ = {a,b,c}; 1/3.
    assert abs(jaccard({"a", "b"}, {"b", "c"}) - 1 / 3) < 1e-9


def test_jaccard_two_empty_sets_is_one_by_convention():
    # Empty predicted vs empty golden: there's nothing to disagree about.
    assert jaccard(set(), set()) == 1.0


# ---------------------------------------------------------------- matching


def _link(chunk_ids: list[str], claim: str = "x") -> Link:
    return Link(
        claim=claim,
        confidence=0.5,
        evidence=[Evidence(chunk_id=cid, quote="q") for cid in chunk_ids],
    )


def _golden_link(chunk_ids: list[str], summary: str = "g") -> GoldenLink:
    return GoldenLink(claim_summary=summary, expected_chunk_ids=chunk_ids)


def test_match_picks_max_jaccard_golden_above_threshold():
    pred = [_link(["c_1", "c_2"])]
    golden = [
        _golden_link(["c_9"]),               # jaccard 0 — rejected
        _golden_link(["c_1", "c_2", "c_3"]),  # jaccard 2/3 — wins
        _golden_link(["c_2"]),               # jaccard 1/2 — also passes but lower
    ]
    matches = match_predicted_to_golden(pred, golden)
    assert matches == [(0, 1)]


def test_match_rejects_below_jaccard_threshold():
    pred = [_link(["c_1"])]
    golden = [_golden_link(["c_2", "c_3"])]  # jaccard 0
    assert match_predicted_to_golden(pred, golden) == []


def test_match_does_not_double_assign_golden():
    pred = [_link(["c_1", "c_2"]), _link(["c_1", "c_2"])]
    golden = [_golden_link(["c_1", "c_2"])]  # both predictions tie for this one
    matches = match_predicted_to_golden(pred, golden)
    # Exactly one match — the second prediction can't reuse the same golden.
    assert len(matches) == 1
    assert matches[0][1] == 0


# ---------------------------------------------------------------- composite


def test_score_perfect_match_with_perfect_claim_quality():
    report = ConnectionReport(
        idea_a="a",
        idea_b="b",
        links=[_link(["c_1", "c_2"])],
    )
    golden = [GoldenConnection(id="g1", idea_a="a", idea_b="b", expected_links=[_golden_link(["c_1", "c_2"])])]
    out = score_connection_predictions(
        report, golden, judge=_FakeJudge(['{"score": 1.0}'])
    )
    assert isinstance(out, ConnectionMetricResult)
    assert out.matched == 1
    assert out.total_predicted == 1
    assert out.total_golden == 1
    assert out.precision == 1.0
    assert out.recall == 1.0
    assert out.f1 == 1.0
    assert out.mean_claim_quality == 1.0
    assert out.connection_score == 1.0


def test_score_partial_precision_recall():
    # 2 predictions, 1 matches the only golden -> precision 0.5, recall 1.0.
    report = ConnectionReport(
        idea_a="a",
        idea_b="b",
        links=[_link(["c_1", "c_2"]), _link(["c_9"])],
    )
    golden = [GoldenConnection(id="g1", idea_a="a", idea_b="b", expected_links=[_golden_link(["c_1", "c_2"])])]
    out = score_connection_predictions(
        report, golden, judge=_FakeJudge(['{"score": 1.0}'])
    )
    assert out.matched == 1
    assert out.precision == 0.5
    assert out.recall == 1.0
    # F1 = 2 * 0.5 * 1.0 / (0.5 + 1.0) = 2/3
    assert abs(out.f1 - 2 / 3) < 1e-9
    # claim_quality of the only match is 1.0 -> connection_score = F1
    assert abs(out.connection_score - 2 / 3) < 1e-9


def test_score_no_predictions_collapses_to_zero():
    report = ConnectionReport(idea_a="a", idea_b="b", links=[], no_connection_found=True)
    golden = [GoldenConnection(id="g1", idea_a="a", idea_b="b", expected_links=[_golden_link(["c_1"])])]
    out = score_connection_predictions(report, golden, judge=_FakeJudge([]))
    assert out.matched == 0
    assert out.precision == 0.0
    assert out.recall == 0.0
    assert out.f1 == 0.0
    assert out.connection_score == 0.0


def test_score_no_golden_returns_zero_without_judge_calls():
    report = ConnectionReport(idea_a="a", idea_b="b", links=[_link(["c_1"])])
    judge = _FakeJudge([])
    out = score_connection_predictions(report, [], judge=judge)
    assert out.connection_score == 0.0
    # Judge must not have been called.
    assert judge.calls == []


def test_judge_quality_dampens_score_even_when_matched():
    # Match exists; judge says claim quality is 0.4 -> connection_score = F1 * 0.4
    report = ConnectionReport(
        idea_a="a",
        idea_b="b",
        links=[_link(["c_1", "c_2"])],
    )
    golden = [GoldenConnection(id="g1", idea_a="a", idea_b="b", expected_links=[_golden_link(["c_1", "c_2"])])]
    out = score_connection_predictions(
        report, golden, judge=_FakeJudge(['{"score": 0.4}'])
    )
    assert out.f1 == 1.0
    assert abs(out.mean_claim_quality - 0.4) < 1e-9
    assert abs(out.connection_score - 0.4) < 1e-9


def test_judge_is_not_called_for_unmatched_pairs():
    # Two predictions, only one matches; judge is asked once.
    report = ConnectionReport(
        idea_a="a",
        idea_b="b",
        links=[_link(["c_1", "c_2"]), _link(["c_9"])],
    )
    golden = [GoldenConnection(id="g1", idea_a="a", idea_b="b", expected_links=[_golden_link(["c_1", "c_2"])])]
    judge = _FakeJudge(['{"score": 1.0}'])
    score_connection_predictions(report, golden, judge=judge)
    assert len(judge.calls) == 1
