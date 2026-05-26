"""Tests for the golden QA repository (slice 09).

The on-disk format documented in ``issues/09-qa-eval-harness.md`` is a
list of entries under ``data/datasets/<name>/golden/qa.json``. The
repository is a pure file-IO helper; tests use ``tmp_path`` rather than
a fixed location.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchrag.evals.golden import (
    DEFAULT_DIFFICULTY,
    DEFAULT_SOURCE,
    GoldenQA,
    GoldenQARepository,
)


def test_golden_qa_validates_difficulty_enum():
    with pytest.raises(ValueError):
        GoldenQA(
            id="qa-1",
            question="?",
            answer_texts=["x"],
            answer_chunk_ids=["c_1"],
            difficulty="trivial",  # type: ignore[arg-type]
        )


def test_golden_qa_defaults_for_optional_fields():
    qa = GoldenQA(
        id="qa-1",
        question="what",
        answer_texts=["x"],
        answer_chunk_ids=["c_1"],
    )
    assert qa.difficulty == DEFAULT_DIFFICULTY
    assert qa.source == DEFAULT_SOURCE
    assert qa.tags == []
    assert qa.notes is None


def test_repository_save_and_load_round_trip(tmp_path: Path):
    repo = GoldenQARepository(root=tmp_path)
    entries = [
        GoldenQA(
            id="qa-1",
            question="What is X?",
            answer_texts=["X is ..."],
            answer_chunk_ids=["c_1"],
            difficulty="easy",
            tags=["synthetic"],
            source="synthetic",
        ),
    ]
    repo.save("ds1", entries)

    out_path = tmp_path / "ds1" / "golden" / "qa.json"
    assert out_path.exists()
    raw = json.loads(out_path.read_text())
    assert raw[0]["id"] == "qa-1"

    reloaded = repo.load("ds1")
    assert reloaded == entries


def test_repository_load_missing_returns_empty(tmp_path: Path):
    repo = GoldenQARepository(root=tmp_path)
    assert repo.load("ds-never-touched") == []


def test_repository_append_preserves_existing(tmp_path: Path):
    repo = GoldenQARepository(root=tmp_path)
    repo.save(
        "ds1",
        [
            GoldenQA(
                id="qa-1", question="q1", answer_texts=["a"], answer_chunk_ids=["c_1"]
            )
        ],
    )
    repo.append(
        "ds1",
        [
            GoldenQA(
                id="qa-2", question="q2", answer_texts=["b"], answer_chunk_ids=["c_2"]
            )
        ],
    )
    ids = [q.id for q in repo.load("ds1")]
    assert ids == ["qa-1", "qa-2"]
