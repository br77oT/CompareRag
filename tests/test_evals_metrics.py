"""Pure-function tests for the deterministic retrieval metrics (slice 09).

recall@k / MRR / nDCG@k are the only retrieval-side numbers on the QA
leaderboard. They have closed-form definitions, so they live as pure
functions that take ``predicted`` + ``expected`` chunk-id lists and return
floats — no DB, no LLM, no monkeypatching.
"""

from __future__ import annotations

import math

from benchrag.evals.metrics import mrr, ndcg_at_k, recall_at_k


# ---------------------------------------------------------------- recall@k


def test_recall_at_k_full_hit():
    assert recall_at_k(["c_1", "c_2", "c_3"], ["c_1", "c_2"], k=3) == 1.0


def test_recall_at_k_partial_hit():
    # Two expected, one inside the top-2 cutoff -> 0.5.
    assert recall_at_k(["c_1", "c_4", "c_2"], ["c_1", "c_2"], k=2) == 0.5


def test_recall_at_k_zero_hit():
    assert recall_at_k(["c_9", "c_8"], ["c_1"], k=2) == 0.0


def test_recall_at_k_empty_expected_is_one():
    # Conventional choice: nothing expected -> nothing to miss.
    assert recall_at_k(["c_1"], [], k=1) == 1.0


def test_recall_at_k_does_not_count_duplicates():
    # The set semantics in the spec mean a duplicated predicted entry
    # shouldn't inflate the numerator.
    assert recall_at_k(["c_1", "c_1", "c_2"], ["c_1", "c_2"], k=2) == 0.5


# ---------------------------------------------------------------- MRR


def test_mrr_first_position():
    assert mrr(["c_1", "c_2"], ["c_1"]) == 1.0


def test_mrr_third_position():
    assert math.isclose(mrr(["c_9", "c_8", "c_1"], ["c_1"]), 1 / 3)


def test_mrr_first_expected_wins_when_multiple_expected():
    # MRR is "first expected chunk's reciprocal rank".
    assert mrr(["c_a", "c_2", "c_1"], ["c_1", "c_2"]) == 1 / 2


def test_mrr_no_match_is_zero():
    assert mrr(["c_a", "c_b"], ["c_1"]) == 0.0


def test_mrr_empty_predicted_is_zero():
    assert mrr([], ["c_1"]) == 0.0


# ---------------------------------------------------------------- nDCG@k


def test_ndcg_at_k_perfect_ranking_is_one():
    # All expected at the top of the cutoff -> DCG == IDCG -> 1.0.
    assert math.isclose(ndcg_at_k(["c_1", "c_2"], ["c_1", "c_2"], k=2), 1.0)


def test_ndcg_at_k_reverse_ranking_below_one():
    # Both expected present but ordered after irrelevant chunks -> < 1.
    score = ndcg_at_k(["c_x", "c_1", "c_2"], ["c_1", "c_2"], k=3)
    assert 0 < score < 1


def test_ndcg_at_k_zero_when_no_matches():
    assert ndcg_at_k(["c_x", "c_y"], ["c_1"], k=2) == 0.0


def test_ndcg_at_k_empty_expected_is_one():
    assert ndcg_at_k(["c_1"], [], k=1) == 1.0


def test_ndcg_at_k_truncates_at_k():
    # Expected chunk is at rank 4; k=2 cuts it off, so DCG=0 -> nDCG=0.
    assert ndcg_at_k(["c_a", "c_b", "c_c", "c_1"], ["c_1"], k=2) == 0.0
