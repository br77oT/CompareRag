"""Tests for :class:`ClaimService` (slice 14).

Mirror the connection-service shape: stubbed retriever + generator,
asserting the prompt-shape path + structured-output parsing surface
without a live LLM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from benchrag.claims.models import Stance
from benchrag.claims.service import ClaimService
from benchrag.generation.base import GeneratedResponse
from benchrag.retrieval.base import Hit, RetrievalResult


@dataclass
class _StaticRetriever:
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


def test_analyze_returns_validated_verdict():
    retriever = _StaticRetriever(hits=[_hit("c_1"), _hit("c_2")], queries=[])
    gen = _FakeGenerator(
        answers=[
            '{"claim": "X is true", "stance": "supported", "confidence": 0.8, '
            '"rationale": "evidence in c_1", '
            '"evidence": [{"chunk_id": "c_1", "quote": "X holds", "label": "support"}]}'
        ]
    )
    service = ClaimService(retriever=retriever, generator=gen, k=2)
    verdict = service.analyze("X is true")
    assert verdict.claim == "X is true"
    assert verdict.stance == Stance.SUPPORTED
    assert verdict.confidence == 0.8
    assert verdict.evidence[0].chunk_id == "c_1"
    # One retriever call (broad), one generator call.
    assert retriever.queries == ["X is true"]
    assert len(gen.calls) == 1


def test_analyze_returns_no_evidence_on_malformed():
    retriever = _StaticRetriever(hits=[_hit("c_1")], queries=[])
    gen = _FakeGenerator(answers=["refusing"])
    service = ClaimService(retriever=retriever, generator=gen, k=1)
    verdict = service.analyze("X is true")
    assert verdict.stance == Stance.NO_EVIDENCE
    assert verdict.evidence == []


def test_analyze_returns_no_evidence_on_validation_error():
    # Bad enum value -> Pydantic rejects -> structured failure.
    retriever = _StaticRetriever(hits=[_hit("c_1")], queries=[])
    gen = _FakeGenerator(
        answers=[
            '{"claim": "X", "stance": "uncertain", "confidence": 0.5, '
            '"rationale": "", "evidence": []}'
        ]
    )
    service = ClaimService(retriever=retriever, generator=gen, k=1)
    verdict = service.analyze("X")
    assert verdict.stance == Stance.NO_EVIDENCE
