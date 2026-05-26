"""Golden QA schema + on-disk repository (slice 09).

Each dataset gets a ``data/datasets/<name>/golden/qa.json`` file with a
list of :class:`GoldenQA` entries. The schema mirrors the HITL-resolved
shape in ``issues/09-qa-eval-harness.md``.

The repository is intentionally file-only — we don't shadow the JSON
in SQLite. Operators edit ``qa.json`` directly during early iteration;
slice 17 builds a React surface on top of the same file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Difficulty = Literal["easy", "medium", "hard"]
Source = Literal["synthetic", "curated"]

DEFAULT_DIFFICULTY: Difficulty = "easy"
DEFAULT_SOURCE: Source = "synthetic"


class GoldenQA(BaseModel):
    """A single golden QA entry.

    ``answer_texts`` is a list because the eval harness scores against
    the *best* match — multiple phrasings can be acceptable. Retrieval
    metrics use ``answer_chunk_ids`` as the ground-truth set.
    """

    id: str
    question: str
    answer_texts: list[str] = Field(default_factory=list)
    answer_chunk_ids: list[str] = Field(default_factory=list)
    difficulty: Difficulty = DEFAULT_DIFFICULTY
    tags: list[str] = Field(default_factory=list)
    source: Source = DEFAULT_SOURCE
    notes: str | None = None


@dataclass
class GoldenQARepository:
    """File-backed CRUD for ``data/datasets/<name>/golden/qa.json``.

    ``root`` lets tests point at a ``tmp_path`` instead of the
    production data dir. Production callers default to ``data/datasets``
    via :func:`default_golden_root`.
    """

    root: Path

    def _path(self, dataset_name: str) -> Path:
        return self.root / dataset_name / "golden" / "qa.json"

    def load(self, dataset_name: str) -> list[GoldenQA]:
        path = self._path(dataset_name)
        if not path.exists():
            return []
        raw = json.loads(path.read_text())
        return [GoldenQA.model_validate(r) for r in raw]

    def save(self, dataset_name: str, entries: list[GoldenQA]) -> None:
        path = self._path(dataset_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps([e.model_dump() for e in entries], indent=2, ensure_ascii=False)
        )

    def append(self, dataset_name: str, entries: list[GoldenQA]) -> None:
        existing = self.load(dataset_name)
        existing.extend(entries)
        self.save(dataset_name, existing)


def default_golden_root() -> Path:
    """The default repo root under ``data/datasets``. Production callers use this."""
    return Path(__file__).resolve().parent.parent.parent / "data" / "datasets"
