"""Pydantic model for a ``Dataset`` row."""

from __future__ import annotations

from pydantic import BaseModel


class Dataset(BaseModel):
    id: int
    name: str
    corpus_path: str
    created_at: float
