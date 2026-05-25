"""SQLite persistence for :class:`Trace` rows."""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Any

from benchrag.traces.models import Trace


class TraceNotFoundError(LookupError):
    """Raised when no Trace row matches the given id."""


def save_trace(
    conn: sqlite3.Connection,
    *,
    dataset_id: int,
    stages: list[dict[str, Any]],
    retrieval_results: list[dict[str, Any]],
    prompt: str,
    prompt_tokens: int,
    completion_tokens: int,
    answer: str,
    retriever: str = "dense",
    generator: str = "",
    cost_usd: float = 0.0,
    prices_as_of: str = "",
) -> Trace:
    now = time.time()
    with conn:
        cur = conn.execute(
            """
            INSERT INTO traces(
                dataset_id, stages, retrieval_results,
                prompt, prompt_tokens, completion_tokens,
                answer, created_at, retriever, generator,
                cost_usd, prices_as_of
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                json.dumps(stages),
                json.dumps(retrieval_results),
                prompt,
                prompt_tokens,
                completion_tokens,
                answer,
                now,
                retriever,
                generator,
                cost_usd,
                prices_as_of,
            ),
        )
    return Trace(
        id=cur.lastrowid,
        dataset_id=dataset_id,
        stages=stages,
        retrieval_results=retrieval_results,
        prompt=prompt,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        answer=answer,
        created_at=now,
        retriever=retriever,
        generator=generator,
        cost_usd=cost_usd,
        prices_as_of=prices_as_of,
    )


def get_trace(conn: sqlite3.Connection, trace_id: int) -> Trace:
    row = conn.execute(
        """
        SELECT id, dataset_id, stages, retrieval_results,
               prompt, prompt_tokens, completion_tokens,
               answer, created_at, retriever, generator,
               cost_usd, prices_as_of
        FROM traces WHERE id = ?
        """,
        (trace_id,),
    ).fetchone()
    if row is None:
        raise TraceNotFoundError(f"trace {trace_id} not found")
    return Trace(
        id=row["id"],
        dataset_id=row["dataset_id"],
        stages=json.loads(row["stages"]),
        retrieval_results=json.loads(row["retrieval_results"]),
        prompt=row["prompt"],
        prompt_tokens=row["prompt_tokens"],
        completion_tokens=row["completion_tokens"],
        answer=row["answer"],
        created_at=row["created_at"],
        retriever=row["retriever"],
        generator=row["generator"],
        cost_usd=row["cost_usd"],
        prices_as_of=row["prices_as_of"],
    )
