"""Tiny in-process event bus for the QA-eval streaming endpoint.

Mirrors :mod:`benchrag.goldens.events` (job_id-keyed, append-only log,
drain-based subscription) so the SSE handler in
:mod:`benchrag.api.evals` looks identical to the goldens-synth one.
Terminal events are ``eval_done`` (carries the persisted
:class:`EvalRunResponse` payload) and ``eval_error`` (fatal).

We keep this bus separate from the sweep one because the job id type
differs (UUID string vs. int sweep_id) and the event vocabularies don't
overlap; a shared bus would force Optional[int|str] gymnastics on every
event.
"""

from __future__ import annotations

from dataclasses import dataclass


TERMINAL_EVENT_TYPES = ("eval_done", "eval_error")


@dataclass
class _Subscription:
    """One reader's view into a job's event log."""

    bus: "EvalEventBus"
    job_id: str
    offset: int = 0

    def drain(self) -> list[dict]:
        log = self.bus._log.get(self.job_id, [])
        new = log[self.offset :]
        self.offset = len(log)
        return list(new)

    def is_terminal(self) -> bool:
        log = self.bus._log.get(self.job_id, [])
        return any(e.get("type") in TERMINAL_EVENT_TYPES for e in log)


class EvalEventBus:
    """Process-local pub/sub for QA-eval lifecycle events."""

    def __init__(self) -> None:
        self._log: dict[str, list[dict]] = {}

    def publish(self, *, job_id: str, event: dict) -> None:
        self._log.setdefault(job_id, []).append(event)

    def subscribe(self, *, job_id: str) -> _Subscription:
        self._log.setdefault(job_id, [])
        return _Subscription(bus=self, job_id=job_id)

    def replay(self, job_id: str) -> list[dict]:
        return list(self._log.get(job_id, []))
