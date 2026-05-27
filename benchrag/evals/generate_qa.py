"""Synthetic QA generator (slice 09).

Two surfaces:

- :func:`generate_synthetic_qa` — pure function that takes a list of
  :class:`~benchrag.models.chunk.Chunk` and a :class:`Generator`, samples
  ``n`` chunks without replacement, asks the generator to produce one
  question per sampled chunk, and returns :class:`GoldenQA` entries.
- A ``__main__`` block (``python -m benchrag.evals.generate_qa
  --dataset <name> --pdf <path> --n 200``) that wires the function to
  a real PDF + chunker + Ollama generator and writes the result to
  ``data/datasets/<name>/golden/qa.json``.

Per the slice-09 ticket: one question per chunk, ``difficulty=easy``,
``source=synthetic``. Multi-hop / adversarial entries are hand-authored
later with ``source=curated`` and appended to the same file.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Callable

from benchrag.evals.golden import GoldenQA, GoldenQARepository, default_golden_root
from benchrag.generation.base import Generator
from benchrag.models.chunk import Chunk


_PROMPT_TEMPLATE = (
    "You are generating an evaluation question for a retrieval-augmented "
    "QA benchmark. Read the chunk below and write ONE specific question "
    "that this chunk answers. The question must be unambiguous given the "
    "rest of the corpus — avoid demonstrative pronouns or references to "
    "'the above text'. Return only the question, no extra commentary.\n\n"
    "Chunk:\n{chunk_text}"
)


def generate_synthetic_qa(
    *,
    chunks: list[Chunk],
    generator: Generator,
    n: int,
    rng: random.Random | None = None,
    on_progress: Callable[[int, int, GoldenQA], None] | None = None,
) -> list[GoldenQA]:
    """Sample ``n`` chunks and ask the generator for one question per chunk.

    Sampling is *without replacement*: if ``n`` exceeds the corpus size,
    every chunk gets one question (and no more). ``rng`` is injectable
    so tests get deterministic sampling without monkeypatching the
    global ``random`` state.

    ``on_progress(index, total, entry)`` fires after each entry is built
    so the synthesize-all orchestrator (slice 23) can stream per-item
    events to the UI without owning the inner loop.
    """
    if rng is None:
        rng = random.Random()
    k = min(n, len(chunks))
    if k == 0:
        return []
    sampled = rng.sample(chunks, k)

    entries: list[GoldenQA] = []
    for i, chunk in enumerate(sampled):
        messages = [
            {"role": "system", "content": "You write evaluation questions."},
            {
                "role": "user",
                "content": _PROMPT_TEMPLATE.format(chunk_text=chunk.text),
            },
        ]
        resp = generator.chat(messages)
        question = (resp.answer or "").strip()
        entry = GoldenQA(
            id=f"qa-{i + 1:04d}",
            question=question,
            answer_texts=[chunk.text],
            answer_chunk_ids=[chunk.chunk_id],
            difficulty="easy",
            tags=["synthetic"],
            source="synthetic",
        )
        entries.append(entry)
        if on_progress is not None:
            on_progress(i + 1, k, entry)
    return entries


def _cli(argv: list[str] | None = None) -> int:
    """``python -m benchrag.evals.generate_qa --dataset <name> --pdf <path>``.

    Parses a PDF with the configured Docling parser, chunks it with the
    structure-aware chunker, samples ``n`` chunks, and writes the
    resulting questions to ``data/datasets/<name>/golden/qa.json``.
    Existing entries are preserved (appended to) so the operator can
    accumulate goldens incrementally.
    """
    parser = argparse.ArgumentParser(description="Generate synthetic QA goldens.")
    parser.add_argument("--dataset", required=True, help="Dataset name (folder under data/datasets/)")
    parser.add_argument("--pdf", required=True, help="Absolute path to the corpus PDF")
    parser.add_argument("--n", type=int, default=200, help="Number of questions to generate")
    parser.add_argument("--seed", type=int, default=None, help="RNG seed for sampling")
    parser.add_argument(
        "--out-root",
        default=None,
        help="Override the data/datasets/ root (mainly for tests).",
    )
    args = parser.parse_args(argv)

    # Lazy imports — these pull heavy deps (tiktoken / docling), avoid
    # paying for them when the module is imported solely for the pure
    # function in tests.
    from benchrag.chunking import ChunkerRegistry
    from benchrag.generation.ollama import OllamaGenerator
    from benchrag.ingestion.document_processor import parse_pdf
    from benchrag.settings import settings

    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    chunker = ChunkerRegistry(token_counter_factory=lambda: lambda t: len(enc.encode(t))).build(
        f'structure:{{"target_tokens":{settings.chunk_target_tokens}}}'
    )
    sections = parse_pdf(args.pdf)
    chunks = chunker.chunk(sections, source_path=args.pdf)
    if not chunks:
        print(f"no chunks parsed from {args.pdf}", file=sys.stderr)
        return 1

    generator = OllamaGenerator(model=settings.ollama_model)
    entries = generate_synthetic_qa(
        chunks=chunks,
        generator=generator,
        n=args.n,
        rng=random.Random(args.seed) if args.seed is not None else None,
    )

    root = Path(args.out_root) if args.out_root else default_golden_root()
    repo = GoldenQARepository(root=root)
    repo.append(args.dataset, entries)
    print(f"wrote {len(entries)} entries to {repo._path(args.dataset)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
