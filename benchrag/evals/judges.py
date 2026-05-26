"""LLM-as-judge generation metrics (slice 09).

Three judges, each a ~50 LOC function that:

1. Builds a small prompt from the answer + retrieved chunks.
2. Asks the configured :class:`~benchrag.generation.Generator` to score
   the artifact on 0..1 and return JSON.
3. Parses the JSON envelope, clamps the score, averages where the metric
   is per-sentence or per-citation.

All three return a uniform :class:`JudgeResult` so the harness can dump
them into the same ``Result`` row without per-metric special cases.

Design notes:

- **No ragas dependency.** The PRD (and slice-09 HITL note) calls for a
  hand-rolled implementation kept under ~300 LOC.
- **Failure is silent-but-zero.** If the judge LLM emits garbage that
  doesn't contain a JSON ``score``, we score 0.0 and keep the raw text
  in ``rationale``. A judge crash would make a sweep cell unable to
  finish, which is worse than a 0.
- **No retries.** The judge calls in this slice are sequential; slice 13
  will parallelise across cells. Adding a retry loop here would just
  hide judge instability that's load-bearing for the leaderboard.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterable

from benchrag.generation.base import Generator


@dataclass(frozen=True)
class JudgeResult:
    """Uniform return shape for every judge call.

    ``score`` lives in ``[0.0, 1.0]``; ``judge_model`` is the
    ``Generator.generator_id`` the harness used, recorded so the
    ``Result`` row can flag judge/generator family collisions later.
    """

    score: float
    rationale: str
    judge_model: str


_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+", re.DOTALL)
_CITATION_RE = re.compile(r"\[(c_[A-Za-z0-9_-]+)\]")
_JSON_OBJECT_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def split_sentences(text: str) -> list[str]:
    """Naive period/question/exclamation splitter.

    Faithfulness scores each sentence individually; the slice-09 spec
    deliberately keeps the splitter simple and language-agnostic.
    Trailing prose without terminal punctuation is dropped so the
    judge isn't asked to score sentence fragments.
    """
    return [m.group(0).strip() for m in _SENTENCE_RE.finditer(text) if m.group(0).strip()]


def extract_citations(answer: str) -> list[str]:
    """Pull ``[c_xxx]`` chunk ids out of an answer, in source order.

    Duplicates are preserved — citation accuracy averages over
    *citation occurrences*, not unique chunks, so two correct cites to
    the same chunk shouldn't be silently merged.
    """
    return _CITATION_RE.findall(answer)


def parse_judge_json(text: str) -> tuple[float, str]:
    """Pull ``score`` (and optional ``rationale``) out of a judge response.

    The model usually wraps its JSON in prose ("Sure! Here is the
    score: ..."), so we look for the first ``{...}`` block instead of
    requiring the whole response to parse as JSON. Score is clamped
    to ``[0, 1]``. When no JSON object is found we return
    ``(0.0, <raw text>)`` — see module docstring for the rationale.
    """
    for m in _JSON_OBJECT_RE.finditer(text):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or "score" not in obj:
            continue
        try:
            raw_score = float(obj["score"])
        except (TypeError, ValueError):
            continue
        score = max(0.0, min(1.0, raw_score))
        rationale = str(obj.get("rationale", ""))
        return score, rationale
    return 0.0, text.strip()


def _ask_judge(generator: Generator, prompt: str) -> tuple[float, str]:
    messages = [
        {"role": "system", "content": _JUDGE_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    resp = generator.chat(messages)
    return parse_judge_json(resp.answer)


def _judge_id(generator: Generator) -> str:
    return getattr(generator, "generator_id", "")


def _format_chunks(chunks: Iterable[dict[str, Any]]) -> str:
    return "\n".join(f"[{c.get('chunk_id', '?')}] {c.get('text', '')}" for c in chunks)


def judge_faithfulness(
    *,
    answer: str,
    chunks: list[dict[str, Any]],
    generator: Generator,
) -> JudgeResult:
    """Fraction of sentences in ``answer`` that the retrieved chunks support."""
    sentences = split_sentences(answer)
    if not sentences:
        return JudgeResult(score=0.0, rationale="empty answer", judge_model=_judge_id(generator))

    sources = _format_chunks(chunks)
    scores: list[float] = []
    rationales: list[str] = []
    for sentence in sentences:
        prompt = (
            "You are scoring whether a single sentence is supported by the provided sources.\n"
            "Return JSON: {\"score\": 0|1, \"rationale\": \"...\"}. "
            "Score 1 if the sentence is entailed by the sources, 0 otherwise.\n\n"
            f"Sources:\n{sources}\n\n"
            f"Sentence: {sentence}"
        )
        score, rationale = _ask_judge(generator, prompt)
        scores.append(score)
        if rationale:
            rationales.append(rationale)
    return JudgeResult(
        score=sum(scores) / len(scores),
        rationale="; ".join(rationales),
        judge_model=_judge_id(generator),
    )


def judge_answer_relevancy(
    *,
    question: str,
    answer: str,
    generator: Generator,
) -> JudgeResult:
    """How well the answer addresses the question (0..1)."""
    prompt = (
        "You are scoring whether an answer addresses the question. Return JSON: "
        "{\"score\": 0.0-1.0, \"rationale\": \"...\"}. "
        "1.0 = directly and completely; 0.0 = unrelated or refuses to answer.\n\n"
        f"Question: {question}\n\nAnswer: {answer}"
    )
    score, rationale = _ask_judge(generator, prompt)
    return JudgeResult(score=score, rationale=rationale, judge_model=_judge_id(generator))


def judge_citation_accuracy(
    *,
    answer: str,
    chunks: list[dict[str, Any]],
    generator: Generator,
) -> JudgeResult:
    """Fraction of in-answer citations that actually appear in the cited chunk.

    A citation to a chunk id that isn't in ``chunks`` counts as 0
    without an LLM call — the answer literally invented the citation.
    """
    citations = extract_citations(answer)
    if not citations:
        return JudgeResult(score=0.0, rationale="no citations", judge_model=_judge_id(generator))

    chunk_by_id = {c.get("chunk_id"): c for c in chunks if c.get("chunk_id")}
    scores: list[float] = []
    rationales: list[str] = []
    for cid in citations:
        chunk = chunk_by_id.get(cid)
        if chunk is None:
            scores.append(0.0)
            rationales.append(f"hallucinated citation {cid}")
            continue
        prompt = (
            "You are scoring whether a chunk actually supports the claim it was cited "
            "for in an answer. Return JSON: {\"score\": 0|1, \"rationale\": \"...\"}.\n\n"
            f"Answer: {answer}\n\n"
            f"Cited chunk [{cid}]: {chunk.get('text', '')}"
        )
        score, rationale = _ask_judge(generator, prompt)
        scores.append(score)
        if rationale:
            rationales.append(rationale)
    return JudgeResult(
        score=sum(scores) / len(scores),
        rationale="; ".join(rationales),
        judge_model=_judge_id(generator),
    )


_JUDGE_SYSTEM = (
    "You are a strict evaluator. Respond with a single JSON object containing "
    "a numeric \"score\" field. Do not include any text outside the JSON."
)
