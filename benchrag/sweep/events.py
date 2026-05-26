"""Tiny in-process event bus for sweep SSE (slice 13).

The executor calls :meth:`SweepEventBus.publish` to push lifecycle
events; the FastAPI SSE handler calls :meth:`subscribe` and drains the
:class:`Subscription` to ferry events out as ``text/event-stream``.

Design choices:

- **Append-only log per sweep_id**. The bus retains every event so a
  late SSE connection (e.g. operator hits refresh after the sweep
  finished) still gets the full lifecycle replayed. No TTL today —
  the bus is process-local and clears when the FastAPI process
  restarts; the SQLite row is the durable source of truth.
- **No async machinery here**. The bus is sync because the executor is
  sync (called from a background thread). The SSE handler uses
  ``asyncio.sleep`` between drains to poll for new events. A queue +
  ``asyncio.Event`` would be more elegant but adds threading concerns
  that aren't worth it for the single-writer / multi-reader case.
- **Subscriptions are cheap**. They hold an offset into the bus's log
  and ``drain()`` returns everything past it. Multiple subscribers per
  sweep are supported (the operator could have two tabs open).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class _Subscription:
    """One reader's view into the sweep log.

    Returned by :meth:`SweepEventBus.subscribe`; not meant to be
    constructed directly. Holds a reference to the bus + a per-reader
    cursor into the per-sweep log so ``drain()`` is O(new events).
    """

    bus: "SweepEventBus"
    sweep_id: int
    offset: int = 0

    def drain(self) -> list[dict]:
        """Return every event published since the last drain.

        Idempotent only in the sense that calling it again immediately
        returns ``[]`` (no events have arrived); it's not a peek.
        """
        log = self.bus._log.get(self.sweep_id, [])
        new = log[self.offset :]
        self.offset = len(log)
        return list(new)

    def is_terminal(self) -> bool:
        """True iff the log already contains a ``sweep_done`` event.

        The SSE handler uses this to know when to close the stream — a
        late subscriber gets the buffered events drained and then exits
        immediately because the terminal marker is already there.
        """
        log = self.bus._log.get(self.sweep_id, [])
        return any(e.get("type") == "sweep_done" for e in log)


class SweepEventBus:
    """Process-local pub/sub for sweep lifecycle events.

    Constructed once in :mod:`benchrag.api.sweeps` and shared between
    the executor (writer) and the SSE endpoint (reader).
    """

    def __init__(self) -> None:
        self._log: dict[int, list[dict]] = {}

    def publish(self, *, sweep_id: int, event: dict) -> None:
        self._log.setdefault(sweep_id, []).append(event)

    def subscribe(self, *, sweep_id: int) -> _Subscription:
        # Ensure the bucket exists so subscribers can drain even before
        # the first publish lands.
        self._log.setdefault(sweep_id, [])
        return _Subscription(bus=self, sweep_id=sweep_id)

    def replay(self, sweep_id: int) -> list[dict]:
        """Read-only view of every event so far. Used by the API's
        ``GET /sweeps/:id/events`` to write the buffered log out before
        switching to live polling.
        """
        return list(self._log.get(sweep_id, []))
