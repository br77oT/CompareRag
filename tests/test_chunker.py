"""Tests for the chunker package.

Slice 07 promotes chunking from a single class into a strategy package.
The :class:`StructureAwareChunker` keeps its slice-01 behaviour; new
backends :class:`FixedTokenChunker` and :class:`SemanticChunker` join it,
all behind a common :class:`Chunker` Protocol and a
:class:`ChunkerRegistry` keyed by ``"<provider>:<json-config>"`` ids.
"""

from __future__ import annotations

import json

import pytest

from benchrag.chunking import (
    Chunker,
    ChunkerEntry,
    ChunkerRegistry,
    FixedTokenChunker,
    SemanticChunker,
    StructureAwareChunker,
    parse_chunker_id,
)
from benchrag.chunking.base import Section


def _word_tokens(text: str) -> int:
    """Cheap whitespace token count used by tests to keep them dependency-free."""
    return len(text.split())


def _make_structure_chunker(target_tokens: int = 512) -> StructureAwareChunker:
    return StructureAwareChunker(target_tokens=target_tokens, token_counter=_word_tokens)


class TestStructureAwareChunker:
    def test_short_section_becomes_one_chunk(self):
        sections = [Section(heading_path=["Intro"], text="hello world", page=1)]
        chunks = _make_structure_chunker().chunk(sections)
        assert len(chunks) == 1
        assert chunks[0].text == "hello world"
        assert chunks[0].heading_path == ["Intro"]
        assert chunks[0].page == 1
        assert chunks[0].token_count == 2

    def test_each_section_chunked_independently(self):
        """Distinct heading paths never get merged into the same chunk."""
        sections = [
            Section(heading_path=["A"], text="one two three", page=1),
            Section(heading_path=["B"], text="four five six", page=2),
        ]
        chunks = _make_structure_chunker().chunk(sections)
        assert [c.heading_path for c in chunks] == [["A"], ["B"]]
        assert [c.page for c in chunks] == [1, 2]

    def test_long_section_splits_on_paragraphs(self):
        """A section over target_tokens splits at paragraph boundaries first."""
        para_a = " ".join(["a"] * 300)
        para_b = " ".join(["b"] * 300)
        sections = [Section(heading_path=["S"], text=f"{para_a}\n\n{para_b}", page=1)]
        chunks = _make_structure_chunker(target_tokens=400).chunk(sections)
        assert len(chunks) == 2
        assert all(c.heading_path == ["S"] for c in chunks)
        assert chunks[0].text.startswith("a")
        assert chunks[1].text.startswith("b")

    def test_paragraphs_merge_up_to_target(self):
        """Adjacent small paragraphs in the same section merge until target is hit."""
        sections = [
            Section(
                heading_path=["S"],
                text="\n\n".join([" ".join(["w"] * 100)] * 3),
                page=1,
            )
        ]
        chunks = _make_structure_chunker(target_tokens=250).chunk(sections)
        assert len(chunks) == 2
        assert chunks[0].token_count == 200
        assert chunks[1].token_count == 100

    def test_paragraph_larger_than_target_splits_on_sentences(self):
        sentence = "the quick brown fox jumps over the lazy dog. "
        long_para = (sentence * 50).strip()
        sections = [Section(heading_path=["S"], text=long_para, page=1)]
        chunks = _make_structure_chunker(target_tokens=100).chunk(sections)
        assert len(chunks) >= 2
        assert all(c.token_count > 0 for c in chunks)
        assert all(c.token_count <= 100 for c in chunks)

    def test_chunk_ids_are_stable_and_unique(self):
        sections = [
            Section(heading_path=["A"], text="x y", page=1),
            Section(heading_path=["B"], text="x y", page=2),
        ]
        chunks = _make_structure_chunker().chunk(sections)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))
        chunks2 = _make_structure_chunker().chunk(sections)
        assert [c.chunk_id for c in chunks2] == ids

    def test_empty_section_is_skipped(self):
        sections = [
            Section(heading_path=["A"], text="", page=1),
            Section(heading_path=["B"], text="hi", page=1),
        ]
        chunks = _make_structure_chunker().chunk(sections)
        assert [c.heading_path for c in chunks] == [["B"]]

    def test_provenance_carries_source_path(self):
        sections = [Section(heading_path=["S"], text="hello", page=3)]
        chunks = _make_structure_chunker().chunk(sections, source_path="/abs/file.pdf")
        assert chunks[0].source_path == "/abs/file.pdf"
        assert chunks[0].page == 3

    def test_chunker_id_is_canonical(self):
        c = _make_structure_chunker(target_tokens=512)
        # Canonical id: provider then a sorted-key JSON blob of the config.
        assert c.chunker_id == 'structure:{"target_tokens":512}'


class TestFixedTokenChunker:
    """Token-budgeted, sliding-window chunker that ignores Section boundaries.

    Splits the concatenated section text into windows of ``size`` tokens with
    ``overlap`` tokens shared between adjacent windows. The chunker is
    deliberately structure-agnostic — it's the strawman baseline that the
    structure-aware path is supposed to beat in evals.
    """

    def test_packs_into_fixed_sized_windows(self):
        text = " ".join(str(i) for i in range(20))  # 20 tokens
        sections = [Section(heading_path=["S"], text=text, page=1)]
        chunks = FixedTokenChunker(
            size=10, overlap=0, token_counter=_word_tokens
        ).chunk(sections)
        # 20 tokens, size 10, no overlap -> 2 chunks of 10.
        assert len(chunks) == 2
        assert chunks[0].token_count == 10
        assert chunks[1].token_count == 10
        # First chunk contains the first 10 tokens.
        assert chunks[0].text.split() == [str(i) for i in range(10)]
        assert chunks[1].text.split() == [str(i) for i in range(10, 20)]

    def test_overlap_shares_tokens_between_adjacent_windows(self):
        text = " ".join(str(i) for i in range(20))
        sections = [Section(heading_path=["S"], text=text, page=1)]
        chunks = FixedTokenChunker(
            size=10, overlap=4, token_counter=_word_tokens
        ).chunk(sections)
        # 20 tokens, size 10, stride 6 -> windows start at 0, 6, 12 -> 3 chunks.
        assert len(chunks) == 3
        assert chunks[0].text.split() == [str(i) for i in range(0, 10)]
        assert chunks[1].text.split() == [str(i) for i in range(6, 16)]
        assert chunks[2].text.split() == [str(i) for i in range(12, 20)]

    def test_overlap_must_be_less_than_size(self):
        with pytest.raises(ValueError):
            FixedTokenChunker(size=10, overlap=10)

    def test_size_must_be_positive(self):
        with pytest.raises(ValueError):
            FixedTokenChunker(size=0)

    def test_chunker_id_includes_config(self):
        c = FixedTokenChunker(size=256, overlap=32)
        assert c.chunker_id == 'fixed:{"overlap":32,"size":256}'

    def test_empty_input_returns_empty_list(self):
        assert FixedTokenChunker(size=10, overlap=0).chunk([]) == []


class TestSemanticChunker:
    """Paragraph-boundary splitter with a token-budget merge pass.

    Splits each section on double-newline paragraph boundaries, then greedily
    merges adjacent paragraphs as long as the running token count stays at or
    below the budget. Like the structure-aware chunker, it never merges across
    Section boundaries.
    """

    def test_merges_paragraphs_up_to_budget(self):
        sections = [
            Section(
                heading_path=["S"],
                text="\n\n".join([" ".join(["w"] * 60)] * 5),  # 5 × 60 = 300 tokens
                page=1,
            )
        ]
        chunks = SemanticChunker(
            max_tokens=150, token_counter=_word_tokens
        ).chunk(sections)
        # 2 paragraphs fit (60+60=120 <= 150); third spills.
        # Pattern: [120, 120, 60].
        assert [c.token_count for c in chunks] == [120, 120, 60]

    def test_paragraph_over_budget_is_emitted_as_its_own_chunk(self):
        big = " ".join(["w"] * 400)
        sections = [Section(heading_path=["S"], text=big, page=1)]
        chunks = SemanticChunker(
            max_tokens=100, token_counter=_word_tokens
        ).chunk(sections)
        # Semantic chunker keeps paragraph integrity — does not sentence-split
        # over-budget paragraphs (that's the structure-aware chunker's job).
        assert len(chunks) == 1
        assert chunks[0].token_count == 400

    def test_does_not_merge_across_sections(self):
        sections = [
            Section(heading_path=["A"], text="alpha alpha", page=1),
            Section(heading_path=["B"], text="beta beta", page=2),
        ]
        chunks = SemanticChunker(
            max_tokens=1000, token_counter=_word_tokens
        ).chunk(sections)
        assert [c.heading_path for c in chunks] == [["A"], ["B"]]

    def test_chunker_id_includes_config(self):
        c = SemanticChunker(max_tokens=400)
        assert c.chunker_id == 'semantic:{"max_tokens":400}'

    def test_empty_text_skipped(self):
        sections = [Section(heading_path=["S"], text="   ", page=1)]
        assert SemanticChunker(max_tokens=100).chunk(sections) == []


class TestParseChunkerId:
    """``"<provider>:<json-config>"`` parses into (provider, config_dict)."""

    def test_parses_provider_and_config(self):
        provider, config = parse_chunker_id(
            'structure:{"target_tokens":512}'
        )
        assert provider == "structure"
        assert config == {"target_tokens": 512}

    def test_parses_multi_key_config(self):
        provider, config = parse_chunker_id('fixed:{"overlap":32,"size":256}')
        assert provider == "fixed"
        assert config == {"size": 256, "overlap": 32}

    def test_rejects_missing_colon(self):
        with pytest.raises(ValueError):
            parse_chunker_id("structure")

    def test_rejects_unknown_provider(self):
        with pytest.raises(ValueError):
            parse_chunker_id('weird:{"x":1}')

    def test_rejects_non_json_config(self):
        with pytest.raises(ValueError):
            parse_chunker_id("structure:not-json")


class TestChunkerRegistry:
    """The registry lists what's available and builds concrete chunkers by id."""

    def test_lists_three_default_variants(self):
        reg = ChunkerRegistry()
        entries = reg.available()
        ids = {e.id for e in entries}
        # At least one variant per provider; the registry exposes the
        # canonical id so the UI dropdown can submit it verbatim.
        assert any(i.startswith("structure:") for i in ids)
        assert any(i.startswith("fixed:") for i in ids)
        assert any(i.startswith("semantic:") for i in ids)
        # All defaults are available — chunkers don't need API keys.
        assert all(e.available for e in entries)

    def test_build_structure_returns_structure_aware_chunker(self):
        reg = ChunkerRegistry()
        c = reg.build('structure:{"target_tokens":512}')
        assert isinstance(c, StructureAwareChunker)
        assert c.target_tokens == 512

    def test_build_fixed_returns_fixed_token_chunker(self):
        reg = ChunkerRegistry()
        c = reg.build('fixed:{"size":256,"overlap":32}')
        assert isinstance(c, FixedTokenChunker)
        assert c.size == 256
        assert c.overlap == 32

    def test_build_semantic_returns_semantic_chunker(self):
        reg = ChunkerRegistry()
        c = reg.build('semantic:{"max_tokens":400}')
        assert isinstance(c, SemanticChunker)
        assert c.max_tokens == 400

    def test_built_chunker_satisfies_protocol(self):
        reg = ChunkerRegistry()
        c: Chunker = reg.build('structure:{"target_tokens":512}')
        assert callable(getattr(c, "chunk", None))
        assert isinstance(c.chunker_id, str)

    def test_entries_carry_canonical_ids_for_round_trip(self):
        reg = ChunkerRegistry()
        for e in reg.available():
            # The id the registry advertises must be parseable + buildable.
            parse_chunker_id(e.id)
            built = reg.build(e.id)
            assert built.chunker_id == e.id
            assert isinstance(e, ChunkerEntry)
            # Round-trip through json to ensure canonical formatting.
            _, cfg = parse_chunker_id(e.id)
            assert json.loads(e.id.split(":", 1)[1]) == cfg


class TestBboxPropagation:
    """Slice 16: chunks inherit ``Section.bbox`` so citation hovers can
    crop the source PDF region. A section without bbox produces chunks
    with ``bbox = None`` so legacy ingest paths keep working."""

    def test_structure_chunker_propagates_bbox(self):
        sections = [
            Section(
                heading_path=["S"],
                text="hello world",
                page=1,
                bbox=[10.0, 20.0, 100.0, 50.0],
            )
        ]
        chunks = _make_structure_chunker().chunk(sections)
        assert chunks[0].bbox == [10.0, 20.0, 100.0, 50.0]

    def test_structure_chunker_bbox_is_none_when_absent(self):
        sections = [Section(heading_path=["S"], text="hello", page=1)]
        chunks = _make_structure_chunker().chunk(sections)
        assert chunks[0].bbox is None

    def test_fixed_chunker_propagates_bbox_from_origin_section(self):
        sections = [
            Section(
                heading_path=["S"],
                text=" ".join(["w"] * 20),
                page=1,
                bbox=[5.0, 5.0, 50.0, 50.0],
            )
        ]
        chunks = FixedTokenChunker(
            size=10, overlap=0, token_counter=_word_tokens
        ).chunk(sections)
        assert all(c.bbox == [5.0, 5.0, 50.0, 50.0] for c in chunks)

    def test_semantic_chunker_propagates_bbox(self):
        sections = [
            Section(
                heading_path=["S"],
                text="alpha\n\nbeta",
                page=1,
                bbox=[1.0, 2.0, 3.0, 4.0],
            )
        ]
        chunks = SemanticChunker(
            max_tokens=100, token_counter=_word_tokens
        ).chunk(sections)
        assert all(c.bbox == [1.0, 2.0, 3.0, 4.0] for c in chunks)
