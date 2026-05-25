"""Unit tests for :class:`benchrag.traces.tracer.Tracer`.

The Tracer is a pure, in-process timer + payload accumulator. Wiring it into
the query path lives in :mod:`benchrag.api.ingest_query`.
"""

from __future__ import annotations

import time

import pytest

from benchrag.traces.tracer import Tracer


def test_tracer_records_a_stage_with_a_nonzero_duration():
    tracer = Tracer()
    with tracer.stage("retrieve"):
        time.sleep(0.005)
    assert len(tracer.stages) == 1
    stage = tracer.stages[0]
    assert stage["stage_name"] == "retrieve"
    assert stage["duration_ms"] >= 5
    assert stage["started_at"] > 0


def test_tracer_records_stages_in_order():
    tracer = Tracer()
    with tracer.stage("embed_query"):
        pass
    with tracer.stage("retrieve"):
        pass
    with tracer.stage("generate"):
        pass
    assert [s["stage_name"] for s in tracer.stages] == [
        "embed_query",
        "retrieve",
        "generate",
    ]


def test_tracer_captures_stage_duration_even_when_block_raises():
    tracer = Tracer()
    with pytest.raises(RuntimeError):
        with tracer.stage("retrieve"):
            raise RuntimeError("boom")
    assert len(tracer.stages) == 1
    assert tracer.stages[0]["stage_name"] == "retrieve"
    assert tracer.stages[0]["duration_ms"] >= 0


def test_tracer_payload_attributes_default_empty():
    tracer = Tracer()
    assert tracer.stages == []
    assert tracer.retrieval_results == []
    assert tracer.prompt == ""
    assert tracer.prompt_tokens == 0
    assert tracer.completion_tokens == 0
    assert tracer.answer == ""


def test_tracer_payload_attributes_are_assignable():
    tracer = Tracer()
    tracer.retrieval_results = [{"chunk_id": "c1", "score": 0.9}]
    tracer.prompt = "Sources: ..."
    tracer.prompt_tokens = 100
    tracer.completion_tokens = 50
    tracer.answer = "the answer"
    assert tracer.retrieval_results == [{"chunk_id": "c1", "score": 0.9}]
    assert tracer.prompt == "Sources: ..."
    assert tracer.prompt_tokens == 100
    assert tracer.completion_tokens == 50
    assert tracer.answer == "the answer"
