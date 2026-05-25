"""Pydantic models for Trace + per-stage timing."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Stage(BaseModel):
    """One leg of the query pipeline (embed_query / retrieve / generate / ...).

    ``started_at`` is a unix timestamp (seconds, float). ``duration_ms`` is the
    measured elapsed wall-clock time in milliseconds.
    """

    stage_name: str
    started_at: float
    duration_ms: int


class Trace(BaseModel):
    id: int
    dataset_id: int
    stages: list[dict[str, Any]] = Field(default_factory=list)
    retrieval_results: list[dict[str, Any]] = Field(default_factory=list)
    prompt: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    answer: str = ""
    created_at: float
    # Which Retriever variant produced ``retrieval_results`` (slice 04).
    # "dense" is the default for backwards compatibility.
    retriever: str = "dense"
    # Which Generator backend produced ``answer`` (slice 05). Format is
    # ``"<provider>:<model>"`` (e.g. ``"ollama:qwen2.5:7b-instruct"``).
    # Empty for rows written before slice 05.
    generator: str = ""
    # Slice 08: total USD cost for this query (embed_query + generate
    # tokens converted via the static price table). 0 for local-only
    # pipelines. ``prices_as_of`` is the date stamp on the price table
    # at the time this Trace was written; the React Trace page renders
    # it as the "prices as of <date>" disclaimer.
    cost_usd: float = 0.0
    prices_as_of: str = ""
