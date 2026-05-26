"""Structured-output parsing for LLM responses (slice 14).

The connections + claims services need Pydantic-validated outputs from
the :class:`Generator` interface. We don't take a dependency on the
``instructor`` library — the existing :mod:`benchrag.evals.judges`
already pulls the first JSON-shaped substring out of LLM responses and
validates it with Pydantic, so this module formalises that pattern as
``parse_structured`` and lets the services route Pydantic ``ValidationError``s
into structured failure values (``no_connection_found=True`` /
``stance=no_evidence``).
"""

from __future__ import annotations

import json
import re
from typing import Type, TypeVar

from pydantic import BaseModel, ValidationError

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

T = TypeVar("T", bound=BaseModel)


def parse_structured(text: str, model_cls: Type[T]) -> T | None:
    """Pull the first JSON object out of ``text`` and validate it.

    Returns ``None`` if no JSON object can be located, the JSON fails
    to parse, or Pydantic rejects it. Callers turn ``None`` into a
    structured failure value appropriate to their domain (e.g.
    ``no_connection_found=True``).

    The first-JSON-object heuristic mirrors
    :func:`benchrag.evals.judges.parse_judge_json` — LLMs typically
    wrap the JSON in prose ("Sure! Here's the report: { ... }"), so
    requiring the whole response to parse would be too brittle.
    """
    m = _JSON_OBJECT_RE.search(text)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    try:
        return model_cls.model_validate(data)
    except ValidationError:
        return None
