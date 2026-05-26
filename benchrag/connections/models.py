"""Structured-output schema for the connections dimension (slice 14).

The :class:`ConnectionReport` is produced by :class:`ConnectionService`
via the :class:`~benchrag.generation.base.Generator` interface and
validated through Pydantic. Malformed LLM responses bubble up as
``ValidationError`` and are caught by the service layer, which returns
an empty report with ``no_connection_found=True`` rather than crashing
the request.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    """One quoted span from a retrieved chunk that supports a link."""

    chunk_id: str
    quote: str = ""


class Link(BaseModel):
    """One predicted relationship between idea A and idea B."""

    claim: str
    evidence: list[Evidence] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class ConnectionReport(BaseModel):
    """LLM-emitted set of links between two ideas in a corpus."""

    idea_a: str
    idea_b: str
    links: list[Link] = Field(default_factory=list)
    no_connection_found: bool = False
