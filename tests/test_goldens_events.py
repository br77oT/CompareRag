"""Tests for the goldens-synthesis event bus (slice 23)."""

from __future__ import annotations

from benchrag.goldens.events import GoldensEventBus, TERMINAL_EVENT_TYPES


def test_publish_then_subscribe_drains_buffered_events():
    bus = GoldensEventBus()
    bus.publish(job_id="job-1", event={"type": "synth_started", "total": 3})
    bus.publish(job_id="job-1", event={"type": "synth_item", "index": 1})

    sub = bus.subscribe(job_id="job-1")
    drained = sub.drain()

    assert [e["type"] for e in drained] == ["synth_started", "synth_item"]
    # Second drain returns nothing until new events land.
    assert sub.drain() == []


def test_subscribe_then_publish_streams_live_events():
    bus = GoldensEventBus()
    sub = bus.subscribe(job_id="job-2")
    assert sub.drain() == []

    bus.publish(job_id="job-2", event={"type": "synth_item", "index": 1})
    bus.publish(job_id="job-2", event={"type": "synth_done"})

    drained = sub.drain()
    assert [e["type"] for e in drained] == ["synth_item", "synth_done"]


def test_terminal_event_types_match_module_constant():
    # Smoke-check: anyone consuming the bus uses the module constant
    # rather than hardcoding the strings.
    assert "synth_done" in TERMINAL_EVENT_TYPES
    assert "synth_error" in TERMINAL_EVENT_TYPES


def test_is_terminal_flips_when_synth_done_published():
    bus = GoldensEventBus()
    sub = bus.subscribe(job_id="job-3")
    assert not sub.is_terminal()
    bus.publish(job_id="job-3", event={"type": "synth_item"})
    assert not sub.is_terminal()
    bus.publish(job_id="job-3", event={"type": "synth_done"})
    assert sub.is_terminal()


def test_is_terminal_flips_on_synth_error_too():
    bus = GoldensEventBus()
    sub = bus.subscribe(job_id="job-err")
    bus.publish(job_id="job-err", event={"type": "synth_error", "message": "boom"})
    assert sub.is_terminal()


def test_subscriptions_are_independent_per_job():
    bus = GoldensEventBus()
    bus.publish(job_id="job-a", event={"type": "synth_item"})
    bus.publish(job_id="job-b", event={"type": "synth_done"})

    sub_a = bus.subscribe(job_id="job-a")
    sub_b = bus.subscribe(job_id="job-b")

    assert [e["type"] for e in sub_a.drain()] == ["synth_item"]
    assert [e["type"] for e in sub_b.drain()] == ["synth_done"]
