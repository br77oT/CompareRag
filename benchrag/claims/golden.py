"""Golden file format + repository for the claims dimension (slice 14).

On-disk format at ``data/datasets/<name>/golden/claims.json``::

    [
      {
        "id": "claim-001",
        "claim": "...",
        "expected_stance": "refuted",
        "expected_evidence": [
          {"chunk_id": "c_55", "label": "refute"},
          {"chunk_id": "c_66", "label": "neutral"}
        ],
        "notes": "..."
      }
    ]
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from benchrag.claims.models import EvidenceLabel, Stance


class GoldenEvidence(BaseModel):
    """One golden evidence pointer for a claim."""

    chunk_id: str
    label: EvidenceLabel


class GoldenClaim(BaseModel):
    """One golden claim entry."""

    id: str
    claim: str
    expected_stance: Stance
    expected_evidence: list[GoldenEvidence] = Field(default_factory=list)
    notes: str | None = None


@dataclass
class GoldenClaimRepository:
    """File-backed CRUD for ``data/datasets/<name>/golden/claims.json``."""

    root: Path

    def _path(self, dataset_name: str) -> Path:
        return self.root / dataset_name / "golden" / "claims.json"

    def load(self, dataset_name: str) -> list[GoldenClaim]:
        path = self._path(dataset_name)
        if not path.exists():
            return []
        raw = json.loads(path.read_text())
        return [GoldenClaim.model_validate(r) for r in raw]

    def save(self, dataset_name: str, entries: list[GoldenClaim]) -> None:
        path = self._path(dataset_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                [e.model_dump(mode="json") for e in entries],
                indent=2,
                ensure_ascii=False,
            )
        )

    def append(self, dataset_name: str, entries: list[GoldenClaim]) -> None:
        existing = self.load(dataset_name)
        existing.extend(entries)
        self.save(dataset_name, existing)
