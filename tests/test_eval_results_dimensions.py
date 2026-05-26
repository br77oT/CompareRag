"""Tests for connection_score / claim_score on EvalResult (slice 14).

Slice 14 lifts ``connection_score`` and ``claim_score`` onto the
``eval_results`` table so the leaderboard's composite-SCORE column
(slice 11) can read real values. Both columns are nullable so QA-only
rows that predate slice 14 still work.
"""

from __future__ import annotations

import sqlite3

from benchrag.evals.harness import EvalScores
from benchrag.evals.results import list_results, save_eval_result
from benchrag.store import db as db_module


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(":memory:", check_same_thread=False)
    c.row_factory = sqlite3.Row
    db_module.migrate(c)
    return c


def _ds_id(conn: sqlite3.Connection) -> int:
    cur = conn.execute(
        "INSERT INTO datasets(name, corpus_path, created_at) VALUES (?, ?, ?)",
        ("ds", "/p", 0),
    )
    return cur.lastrowid


def _scores(**overrides) -> EvalScores:
    base = dict(
        sample_count=1,
        recall_at_k=0.5,
        mrr=0.5,
        ndcg_at_k=0.5,
        faithfulness=0.5,
        answer_relevancy=0.5,
        citation_accuracy=0.5,
        stage_p50_ms={},
        stage_p95_ms={},
        total_cost_usd=0.0,
        judge_model="ollama:fake",
        connection_score=None,
        claim_score=None,
    )
    base.update(overrides)
    return EvalScores(**base)


def test_connection_and_claim_scores_default_to_none():
    conn = _conn()
    ds = _ds_id(conn)
    save_eval_result(
        conn,
        dataset_id=ds,
        parser="p",
        chunker="c",
        embedder="e",
        retriever="dense",
        generator="g",
        vector_store="local_qdrant",
        scores=_scores(),
        judge_bias_flag=False,
    )
    [row] = list_results(conn, ds)
    assert row.connection_score is None
    assert row.claim_score is None


def test_connection_and_claim_scores_round_trip_when_provided():
    conn = _conn()
    ds = _ds_id(conn)
    save_eval_result(
        conn,
        dataset_id=ds,
        parser="p",
        chunker="c",
        embedder="e",
        retriever="dense",
        generator="g",
        vector_store="local_qdrant",
        scores=_scores(connection_score=0.42, claim_score=0.73),
        judge_bias_flag=False,
    )
    [row] = list_results(conn, ds)
    assert row.connection_score == 0.42
    assert row.claim_score == 0.73
