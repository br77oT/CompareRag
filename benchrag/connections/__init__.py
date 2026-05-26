"""Connections dimension (slice 14).

A *connection* is a relationship between two ideas in a corpus. The
:class:`ConnectionService` drives an LLM to emit a structured
:class:`ConnectionReport`; the metric in :mod:`benchrag.connections.metrics`
scores it against a hand-curated golden file.
"""

from benchrag.connections.models import ConnectionReport, Evidence, Link

__all__ = ["ConnectionReport", "Evidence", "Link"]
