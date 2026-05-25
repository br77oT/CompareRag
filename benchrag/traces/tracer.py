"""In-process timer + payload accumulator for one query."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator


class Tracer:
    """Records per-stage durations + the assembled query payload.

    Usage::

        tracer = Tracer()
        with tracer.stage("embed_query"):
            qvec = embedder.embed([q])[0]
        with tracer.stage("retrieve"):
            hits = qdrant.search_dense(...)
        tracer.retrieval_results = hits
        ...

    A stage that raises still records its duration; the exception propagates so
    the caller decides whether to keep the partial trace.
    """

    def __init__(self) -> None:
        self.stages: list[dict[str, Any]] = []
        self.retrieval_results: list[dict[str, Any]] = []
        self.prompt: str = ""
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.answer: str = ""

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        started_at = time.time()
        started = time.perf_counter()
        try:
            yield
        finally:
            duration_ms = int((time.perf_counter() - started) * 1000)
            self.stages.append(
                {
                    "stage_name": name,
                    "started_at": started_at,
                    "duration_ms": duration_ms,
                }
            )
