"""Tiny in-process event bus for the one-click goldens synthesiser (slice 23).

Mirrors :mod:`benchrag.sweep.events` — same append-only-log shape and
``Subscription.drain()`` API — but keyed by a string ``job_id`` (UUID)
because synthesis jobs are ephemeral and have no SQLite row. Terminal
events are ``synth_done`` (normal) and ``synth_error`` (fatal); the
SSE handler closes the stream on either.

Why a separate bus from the sweep one: jobs use different id types
(int sweep_id vs. str job_id), the event vocabularies don't overlap,
and sharing would require Optional[int|str] gymnastics on every event.
The runtime cost of a second bus instance is negligible.
"""

from __future__ import annotations

from dataclasses import dataclass


# Event ``type`` values that close the stream. Kept as a module-level
# tuple so the SSE handler and any future test helper share the list.
TERMINAL_EVENT_TYPES = ("synth_done", "synth_error")


@dataclass
class _Subscription:
    """One reader's view into a job's event log."""

    bus: "GoldensEventBus"
    job_id: str
    offset: int = 0

    def drain(self) -> list[dict]:
        """Return every event published since the last drain."""
        log = self.bus._log.get(self.job_id, [])
        new = log[self.offset :]
        self.offset = len(log)
        return list(new)

    def is_terminal(self) -> bool:
        """True iff a terminal event is already in the log."""
        log = self.bus._log.get(self.job_id, [])
        return any(e.get("type") in TERMINAL_EVENT_TYPES for e in log)


class GoldensEventBus:
    """Process-local pub/sub for goldens synthesis lifecycle events."""

    def __init__(self) -> None:
        self._log: dict[str, list[dict]] = {}

    def publish(self, *, job_id: str, event: dict) -> None:
        self._log.setdefault(job_id, []).append(event)

    def subscribe(self, *, job_id: str) -> _Subscription:
        # Pre-create the bucket so a subscription opened *before* the
        # first publish still works.
        self._log.setdefault(job_id, [])
        return _Subscription(bus=self, job_id=job_id)

    def replay(self, job_id: str) -> list[dict]:
        return list(self._log.get(job_id, []))
