"""Tests for ``parse_structured`` (slice 14).

Pure helper that pulls the first JSON-shaped substring out of LLM
prose and validates it against a Pydantic model. Returns ``None`` on
any failure path so the caller can map to a structured failure value.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from benchrag.generation.structured import parse_structured


class _Sample(BaseModel):
    name: str
    score: float = Field(ge=0.0, le=1.0)


def test_parses_bare_json_object():
    out = parse_structured('{"name": "x", "score": 0.5}', _Sample)
    assert out == _Sample(name="x", score=0.5)


def test_parses_json_wrapped_in_prose():
    out = parse_structured(
        'Sure! Here is the result: {"name": "x", "score": 0.5} hope it helps.',
        _Sample,
    )
    assert out is not None
    assert out.name == "x"


def test_returns_none_when_no_json():
    assert parse_structured("the model refused", _Sample) is None


def test_returns_none_on_validation_error():
    # score out of range -> Pydantic rejects.
    assert parse_structured('{"name": "x", "score": 1.5}', _Sample) is None


def test_returns_none_when_required_field_missing():
    assert parse_structured('{"score": 0.5}', _Sample) is None
