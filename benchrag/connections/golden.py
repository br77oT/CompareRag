"""Golden file format + repository for the connections dimension (slice 14).

On-disk format at ``data/datasets/<name>/golden/connections.json``::

    [
      {
        "id": "conn-001",
        "idea_a": "...",
        "idea_b": "...",
        "expected_links": [
          {"claim_summary": "...", "expected_chunk_ids": ["c_1", "c_2"]}
        ],
        "notes": "..."
      }
    ]

The repository is file-only and mirrors the
:class:`~benchrag.evals.golden.GoldenQARepository` shape so the future
Datasets UI (slice 17) can edit all three golden formats uniformly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field


class GoldenLink(BaseModel):
    """One golden link description.

    ``claim_summary`` is a one-line description of the relationship the
    operator expects the predicted ``Link.claim`` to articulate; it
    feeds the judge prompt used to score matched-pair claim quality.
    """

    claim_summary: str
    expected_chunk_ids: list[str] = Field(default_factory=list)


class GoldenConnection(BaseModel):
    """One golden connection entry."""

    id: str
    idea_a: str
    idea_b: str
    expected_links: list[GoldenLink] = Field(default_factory=list)
    notes: str | None = None


@dataclass
class GoldenConnectionRepository:
    """File-backed CRUD for ``data/datasets/<name>/golden/connections.json``."""

    root: Path

    def _path(self, dataset_name: str) -> Path:
        return self.root / dataset_name / "golden" / "connections.json"

    def load(self, dataset_name: str) -> list[GoldenConnection]:
        path = self._path(dataset_name)
        if not path.exists():
            return []
        raw = json.loads(path.read_text())
        return [GoldenConnection.model_validate(r) for r in raw]

    def save(self, dataset_name: str, entries: list[GoldenConnection]) -> None:
        path = self._path(dataset_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                [e.model_dump() for e in entries],
                indent=2,
                ensure_ascii=False,
            )
        )

    def append(self, dataset_name: str, entries: list[GoldenConnection]) -> None:
        existing = self.load(dataset_name)
        existing.extend(entries)
        self.save(dataset_name, existing)
