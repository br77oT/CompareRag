"""Tests for the ``Result`` row repository (slice 09).

A ``Result`` row aggregates one (approach, dimension="qa") eval against
one dataset. The leaderboard (slice 10) reads these rows to populate
its table.
"""

from __future__ import annotations

import sqlite3

from benchrag.evals.results import (
    EvalResultRow,
    list_results,
    save_eval_result,
)
from benchrag.evals.harness import EvalScores
from benchrag.store import db as db_module


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(":memory:", check_same_thread=False)
    c.row_factory = sqlite3.Row
    db_module.migrate(c)
    return c


def _scores() -> EvalScores:
    return EvalScores(
        sample_count=2,
        recall_at_k=0.75,
        mrr=0.5,
        ndcg_at_k=0.6,
        faithfulness=0.8,
        answer_relevancy=0.9,
        citation_accuracy=0.7,
        stage_p50_ms={"generate": 100.0},
        stage_p95_ms={"generate": 200.0},
        total_cost_usd=0.05,
        judge_model="ollama:qwen2.5:14b-instruct",
    )


def _ds_id(conn) -> int:
    """Helper: insert a row in datasets so the FK is satisfied."""
    cur = conn.execute(
        "INSERT INTO datasets(name, corpus_path, created_at) VALUES (?, ?, ?)",
        ("ds", "/p", 0),
    )
    return cur.lastrowid


def test_save_and_list_eval_result_round_trip():
    conn = _conn()
    ds_id = _ds_id(conn)
    saved = save_eval_result(
        conn,
        dataset_id=ds_id,
        parser="docling",
        chunker="structure:{}",
        embedder="bge:bge-small",
        retriever="hybrid",
        generator="ollama:qwen2.5:7b-instruct",
        vector_store="local_qdrant",
        scores=_scores(),
        judge_bias_flag=False,
    )
    assert saved.id > 0
    assert saved.dimension == "qa"
    assert saved.retriever == "hybrid"

    rows = list_results(conn, ds_id)
    assert len(rows) == 1
    assert rows[0].dataset_id == ds_id
    assert rows[0].recall_at_k == 0.75
    assert rows[0].judge_model == "ollama:qwen2.5:14b-instruct"
    assert rows[0].judge_bias_flag is False
    assert rows[0].stage_p50_ms == {"generate": 100.0}


def test_total_runtime_ms_round_trips_when_provided():
    conn = _conn()
    ds_id = _ds_id(conn)
    saved = save_eval_result(
        conn,
        dataset_id=ds_id,
        parser="docling",
        chunker="structure:{}",
        embedder="bge:bge-small",
        retriever="dense",
        generator="ollama:qwen2.5:7b-instruct",
        vector_store="local_qdrant",
        scores=_scores(),
        judge_bias_flag=False,
        total_runtime_ms=12_345.67,
    )
    assert saved.total_runtime_ms == 12_345.67
    [row] = list_results(conn, ds_id)
    assert row.total_runtime_ms == 12_345.67


def test_total_runtime_ms_defaults_to_none():
    """Legacy rows + callers that don't pass the new kwarg stay None."""
    conn = _conn()
    ds_id = _ds_id(conn)
    save_eval_result(
        conn,
        dataset_id=ds_id,
        parser="docling",
        chunker="structure:{}",
        embedder="bge:bge-small",
        retriever="dense",
        generator="ollama:qwen2.5:7b-instruct",
        vector_store="local_qdrant",
        scores=_scores(),
        judge_bias_flag=False,
    )
    [row] = list_results(conn, ds_id)
    assert row.total_runtime_ms is None


def test_judge_bias_flag_is_persisted():
    conn = _conn()
    ds_id = _ds_id(conn)
    save_eval_result(
        conn,
        dataset_id=ds_id,
        parser="docling",
        chunker="structure:{}",
        embedder="bge:bge-small",
        retriever="dense",
        generator="ollama:qwen2.5:7b-instruct",
        vector_store="local_qdrant",
        scores=_scores(),
        # Judge and generator both ollama: -> family collision -> flag.
        judge_bias_flag=True,
    )
    [row] = list_results(conn, ds_id)
    assert row.judge_bias_flag is True


def test_sample_trace_id_round_trips_when_provided():
    """Slice 10: ``sample_trace_id`` links a Result row back to one
    representative Trace from the eval run so the leaderboard can
    navigate "click row → trace from this approach"."""
    conn = _conn()
    ds_id = _ds_id(conn)
    # Insert a trace row first so the FK has a target.
    conn.execute(
        "INSERT INTO traces(dataset_id, stages, retrieval_results, prompt,"
        " prompt_tokens, completion_tokens, answer, created_at)"
        " VALUES (?, '[]', '[]', 'p', 0, 0, 'a', 0)",
        (ds_id,),
    )
    trace_id = conn.execute("SELECT last_insert_rowid() AS i").fetchone()["i"]

    saved = save_eval_result(
        conn,
        dataset_id=ds_id,
        parser="p",
        chunker="c",
        embedder="e",
        retriever="dense",
        generator="g",
        vector_store="local_qdrant",
        scores=_scores(),
        judge_bias_flag=False,
        sample_trace_id=trace_id,
    )
    assert saved.sample_trace_id == trace_id
    [row] = list_results(conn, ds_id)
    assert row.sample_trace_id == trace_id


def test_sample_trace_id_defaults_to_none():
    """Pre-slice-10 rows + callers that don't pass an id should still
    work — ``sample_trace_id`` is nullable so the leaderboard simply
    hides the link for those rows."""
    conn = _conn()
    ds_id = _ds_id(conn)
    save_eval_result(
        conn,
        dataset_id=ds_id,
        parser="p",
        chunker="c",
        embedder="e",
        retriever="dense",
        generator="g",
        vector_store="local_qdrant",
        scores=_scores(),
        judge_bias_flag=False,
    )
    [row] = list_results(conn, ds_id)
    assert row.sample_trace_id is None


def test_list_results_filters_by_dataset():
    conn = _conn()
    ds_a = _ds_id(conn)
    cur = conn.execute(
        "INSERT INTO datasets(name, corpus_path, created_at) VALUES (?, ?, ?)",
        ("other", "/p", 0),
    )
    ds_b = cur.lastrowid

    for ds in (ds_a, ds_b, ds_a):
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

    rows_a = list_results(conn, ds_a)
    rows_b = list_results(conn, ds_b)
    assert len(rows_a) == 2
    assert len(rows_b) == 1
    assert all(isinstance(r, EvalResultRow) for r in rows_a)
