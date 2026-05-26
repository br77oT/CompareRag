"""Tests for :class:`ConnectionService` (slice 14).

The service drives a retriever + generator + Pydantic validator and
returns a :class:`ConnectionReport`. The tests stub the retriever and
generator so the prompt-shape + structured-output-parsing path is
exercised without a live LLM.

Per AC 7: malformed LLM responses surface as structured failures
(``no_connection_found=True``), not crashes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from benchrag.connections.service import ConnectionService
from benchrag.generation.base import GeneratedResponse
from benchrag.retrieval.base import Hit, RetrievalResult


@dataclass
class _StaticRetriever:
    """Always returns the same canned hits + records the queries it saw."""

    hits: list[Hit]
    queries: list[str]

    def retrieve(self, question: str, *, k: int) -> RetrievalResult:
        self.queries.append(question)
        return RetrievalResult(hits=self.hits[:k], retriever="dense", timings=[])


class _FakeGenerator:
    generator_id = "ollama:fake"

    def __init__(self, answers: list[str]):
        self._answers = list(answers)
        self.calls: list[list[dict]] = []

    def chat(self, messages, **_: Any) -> GeneratedResponse:
        self.calls.append(messages)
        return GeneratedResponse(
            answer=self._answers.pop(0),
            model="fake",
            generator_id=self.generator_id,
        )


def _hit(chunk_id: str, text: str = "x") -> Hit:
    return Hit(chunk_id=chunk_id, text=text, score=0.9)


def test_analyze_returns_validated_connection_report():
    retriever = _StaticRetriever(
        hits=[_hit("c_1"), _hit("c_2")],
        queries=[],
    )
    gen = _FakeGenerator(
        answers=[
            '{"idea_a": "a", "idea_b": "b", "links": ['
            '{"claim": "they coexist", "confidence": 0.7, '
            '"evidence": [{"chunk_id": "c_1", "quote": "..."}]}'
            "], \"no_connection_found\": false}"
        ]
    )
    service = ConnectionService(retriever=retriever, generator=gen, k=2)

    report = service.analyze("a", "b")

    assert report.idea_a == "a"
    assert report.idea_b == "b"
    assert len(report.links) == 1
    assert report.links[0].claim == "they coexist"
    assert report.links[0].evidence[0].chunk_id == "c_1"
    # Three retriever queries: A, B, and combined.
    assert retriever.queries == ["a", "b", "a b"]
    # One generator call (the structured-output ask).
    assert len(gen.calls) == 1


def test_analyze_returns_no_connection_on_malformed_response():
    retriever = _StaticRetriever(hits=[_hit("c_1")], queries=[])
    gen = _FakeGenerator(answers=["the model refused to answer in JSON"])

    service = ConnectionService(retriever=retriever, generator=gen, k=1)
    report = service.analyze("a", "b")

    # Doesn't crash; returns a structured empty report.
    assert report.idea_a == "a"
    assert report.idea_b == "b"
    assert report.links == []
    assert report.no_connection_found is True


def test_analyze_returns_no_connection_on_validation_error():
    # Confidence > 1.0 -> Pydantic rejects -> structured failure.
    retriever = _StaticRetriever(hits=[_hit("c_1")], queries=[])
    gen = _FakeGenerator(
        answers=[
            '{"idea_a": "a", "idea_b": "b", "links": ['
            '{"claim": "x", "confidence": 1.5, "evidence": []}'
            "]}"
        ]
    )
    service = ConnectionService(retriever=retriever, generator=gen, k=1)
    report = service.analyze("a", "b")
    assert report.no_connection_found is True
    assert report.links == []
