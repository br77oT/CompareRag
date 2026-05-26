"""Tests for the LLM-as-judge generation metrics (slice 09).

The judges hand a constructed prompt to a :class:`Generator` and parse a
``{"score", "rationale"}`` JSON envelope back. The tests stub the
Generator with a list of canned responses so the prompts + parsing
shapes are exercised without a live LLM.

Per the PRD §Testing Decisions: cover the *parsing* and *aggregation*
logic; the prompts themselves are LLM-facing text and live in the
module under test.
"""

from __future__ import annotations

from typing import Any

from benchrag.evals.judges import (
    JudgeResult,
    extract_citations,
    judge_answer_relevancy,
    judge_citation_accuracy,
    judge_faithfulness,
    parse_judge_json,
    split_sentences,
)
from benchrag.generation.base import GeneratedResponse


class FakeGenerator:
    """Drains a queue of canned answers; records every chat() call."""

    def __init__(self, *, answers: list[str], generator_id: str = "ollama:fake"):
        self._answers = list(answers)
        self.generator_id = generator_id
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict], **_kwargs: Any) -> GeneratedResponse:
        self.calls.append(messages)
        if not self._answers:
            raise AssertionError("FakeGenerator ran out of canned answers")
        text = self._answers.pop(0)
        return GeneratedResponse(
            answer=text,
            model="fake",
            generator_id=self.generator_id,
            prompt_tokens=1,
            completion_tokens=1,
        )


# ---------------------------------------------------------------- helpers


def test_split_sentences_handles_periods_questions_and_exclamations():
    text = "Flash attention is fast. Is it accurate? Yes, very!"
    assert split_sentences(text) == [
        "Flash attention is fast.",
        "Is it accurate?",
        "Yes, very!",
    ]


def test_split_sentences_returns_empty_on_blank():
    assert split_sentences("") == []
    assert split_sentences("   \n  ") == []


def test_extract_citations_pulls_chunk_ids_in_order():
    answer = "Per [c_1] and also [c_42], the answer is X. See [c_1] again."
    assert extract_citations(answer) == ["c_1", "c_42", "c_1"]


def test_extract_citations_ignores_non_chunk_brackets():
    # Footnote-style numbers should not appear.
    assert extract_citations("see [1] and [c_abc]") == ["c_abc"]


def test_parse_judge_json_accepts_score_only():
    parsed = parse_judge_json('{"score": 0.75}')
    assert parsed == (0.75, "")


def test_parse_judge_json_clamps_and_parses_rationale():
    parsed = parse_judge_json('Extra prose. {"score": 1.4, "rationale": "ok"} trailer')
    assert parsed == (1.0, "ok")


def test_parse_judge_json_clamps_negative_to_zero():
    parsed = parse_judge_json('{"score": -0.5, "rationale": "bad"}')
    assert parsed == (0.0, "bad")


def test_parse_judge_json_falls_back_to_zero_when_no_json():
    parsed = parse_judge_json("the model refused to answer")
    assert parsed == (0.0, "the model refused to answer")


# ---------------------------------------------------------------- faithfulness


def test_judge_faithfulness_averages_supported_sentences():
    chunks = [{"chunk_id": "c_1", "text": "Flash attention is fast."}]
    # Two-sentence answer: first supported, second not.
    answer = "Flash attention is fast. The moon is made of cheese."
    gen = FakeGenerator(answers=['{"score": 1.0}', '{"score": 0.0}'])

    out = judge_faithfulness(answer=answer, chunks=chunks, generator=gen)

    assert isinstance(out, JudgeResult)
    assert out.score == 0.5
    assert out.judge_model == "ollama:fake"
    assert len(gen.calls) == 2


def test_judge_faithfulness_empty_answer_is_zero():
    out = judge_faithfulness(
        answer="",
        chunks=[{"chunk_id": "c_1", "text": "anything"}],
        generator=FakeGenerator(answers=[]),
    )
    assert out.score == 0.0


# ---------------------------------------------------------------- answer relevancy


def test_judge_answer_relevancy_uses_single_call():
    gen = FakeGenerator(answers=['{"score": 0.8, "rationale": "directly addresses"}'])
    out = judge_answer_relevancy(
        question="what?",
        answer="this is the answer",
        generator=gen,
    )
    assert out.score == 0.8
    assert out.rationale == "directly addresses"
    assert len(gen.calls) == 1


# ---------------------------------------------------------------- citation accuracy


def test_judge_citation_accuracy_averages_per_citation():
    # Answer cites two chunks; first accurate, second not.
    answer = "The result is X [c_1] and also Y [c_2]."
    chunks = [
        {"chunk_id": "c_1", "text": "The result is X."},
        {"chunk_id": "c_2", "text": "Unrelated content."},
    ]
    gen = FakeGenerator(answers=['{"score": 1.0}', '{"score": 0.0}'])
    out = judge_citation_accuracy(answer=answer, chunks=chunks, generator=gen)
    assert out.score == 0.5


def test_judge_citation_accuracy_no_citations_is_zero():
    out = judge_citation_accuracy(
        answer="no citations here",
        chunks=[],
        generator=FakeGenerator(answers=[]),
    )
    # No citations to score -> 0 (we don't want a "free" 1.0 here).
    assert out.score == 0.0


def test_judge_citation_accuracy_skips_unknown_chunk_id():
    # The answer cites c_999 but no such chunk exists -> that citation
    # counts as not accurate (score 0) without calling the LLM.
    answer = "Per [c_999]."
    out = judge_citation_accuracy(
        answer=answer,
        chunks=[{"chunk_id": "c_1", "text": "x"}],
        generator=FakeGenerator(answers=[]),
    )
    assert out.score == 0.0
