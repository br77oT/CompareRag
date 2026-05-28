"""``Result`` row persistence (slice 09).

One row per (dataset_id, approach, dimension) eval. The leaderboard
(slice 10) reads from this table; the eval runner writes to it.

This slice keeps ``dimension`` flat-stringly ("qa" for now); slice 14
appends "connection" / "claim" rows for the same approach.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass

from benchrag.evals.harness import EvalScores


@dataclass(frozen=True)
class EvalResultRow:
    """One persisted eval result row."""

    id: int
    dataset_id: int
    dimension: str
    parser: str
    chunker: str
    embedder: str
    retriever: str
    generator: str
    vector_store: str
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
    judge_bias_flag: bool
    sample_trace_id: int | None
    created_at: float
    # Slice 14: optional non-QA dimensions on the same row. ``None``
    # for legacy rows or QA-only runs; a float in ``[0, 1]`` otherwise.
    connection_score: float | None = None
    claim_score: float | None = None
    # Slice 23 follow-up: total wall-clock duration of the eval run in
    # milliseconds. ``None`` for rows written before the column existed.
    total_runtime_ms: float | None = None


def save_eval_result(
    conn: sqlite3.Connection,
    *,
    dataset_id: int,
    parser: str,
    chunker: str,
    embedder: str,
    retriever: str,
    generator: str,
    vector_store: str,
    scores: EvalScores,
    judge_bias_flag: bool,
    dimension: str = "qa",
    sample_trace_id: int | None = None,
    total_runtime_ms: float | None = None,
) -> EvalResultRow:
    """Persist one :class:`EvalScores` aggregate as an ``EvalResultRow``."""
    now = time.time()
    with conn:
        cur = conn.execute(
            """
            INSERT INTO eval_results(
                dataset_id, dimension,
                parser, chunker, embedder, retriever, generator, vector_store,
                sample_count, recall_at_k, mrr, ndcg_at_k,
                faithfulness, answer_relevancy, citation_accuracy,
                stage_p50_ms, stage_p95_ms,
                total_cost_usd, judge_model, judge_bias_flag,
                sample_trace_id, created_at,
                connection_score, claim_score,
                total_runtime_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                dimension,
                parser,
                chunker,
                embedder,
                retriever,
                generator,
                vector_store,
                scores.sample_count,
                scores.recall_at_k,
                scores.mrr,
                scores.ndcg_at_k,
                scores.faithfulness,
                scores.answer_relevancy,
                scores.citation_accuracy,
                json.dumps(scores.stage_p50_ms),
                json.dumps(scores.stage_p95_ms),
                scores.total_cost_usd,
                scores.judge_model,
                1 if judge_bias_flag else 0,
                sample_trace_id,
                now,
                scores.connection_score,
                scores.claim_score,
                total_runtime_ms,
            ),
        )
    return _row_from_id(conn, cur.lastrowid)


def list_results(
    conn: sqlite3.Connection,
    dataset_id: int,
    *,
    dimension: str | None = None,
) -> list[EvalResultRow]:
    """List eval rows for a dataset, optionally filtered by ``dimension``."""
    sql = (
        "SELECT id, dataset_id, dimension,"
        " parser, chunker, embedder, retriever, generator, vector_store,"
        " sample_count, recall_at_k, mrr, ndcg_at_k,"
        " faithfulness, answer_relevancy, citation_accuracy,"
        " stage_p50_ms, stage_p95_ms,"
        " total_cost_usd, judge_model, judge_bias_flag,"
        " sample_trace_id, created_at,"
        " connection_score, claim_score,"
        " total_runtime_ms"
        " FROM eval_results WHERE dataset_id = ?"
    )
    params: tuple = (dataset_id,)
    if dimension is not None:
        sql += " AND dimension = ?"
        params = (dataset_id, dimension)
    sql += " ORDER BY id"
    rows = conn.execute(sql, params).fetchall()
    return [_row_to_model(r) for r in rows]


def _row_from_id(conn: sqlite3.Connection, row_id: int) -> EvalResultRow:
    row = conn.execute(
        "SELECT id, dataset_id, dimension,"
        " parser, chunker, embedder, retriever, generator, vector_store,"
        " sample_count, recall_at_k, mrr, ndcg_at_k,"
        " faithfulness, answer_relevancy, citation_accuracy,"
        " stage_p50_ms, stage_p95_ms,"
        " total_cost_usd, judge_model, judge_bias_flag,"
        " sample_trace_id, created_at,"
        " connection_score, claim_score,"
        " total_runtime_ms"
        " FROM eval_results WHERE id = ?",
        (row_id,),
    ).fetchone()
    return _row_to_model(row)


def _row_to_model(row: sqlite3.Row) -> EvalResultRow:
    return EvalResultRow(
        id=row["id"],
        dataset_id=row["dataset_id"],
        dimension=row["dimension"],
        parser=row["parser"],
        chunker=row["chunker"],
        embedder=row["embedder"],
        retriever=row["retriever"],
        generator=row["generator"],
        vector_store=row["vector_store"],
        sample_count=row["sample_count"],
        recall_at_k=row["recall_at_k"],
        mrr=row["mrr"],
        ndcg_at_k=row["ndcg_at_k"],
        faithfulness=row["faithfulness"],
        answer_relevancy=row["answer_relevancy"],
        citation_accuracy=row["citation_accuracy"],
        stage_p50_ms=json.loads(row["stage_p50_ms"] or "{}"),
        stage_p95_ms=json.loads(row["stage_p95_ms"] or "{}"),
        total_cost_usd=row["total_cost_usd"],
        judge_model=row["judge_model"],
        judge_bias_flag=bool(row["judge_bias_flag"]),
        sample_trace_id=row["sample_trace_id"],
        created_at=row["created_at"],
        connection_score=row["connection_score"],
        claim_score=row["claim_score"],
        total_runtime_ms=row["total_runtime_ms"],
    )
