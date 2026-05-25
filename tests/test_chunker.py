"""Tests for the structure-aware chunker.

The chunker takes a list of structured Sections (heading_path + body text +
page) and emits Chunks of approximately `target_tokens` tokens, never splitting
across heading boundaries unless a single section exceeds the cap.
"""

from __future__ import annotations

from benchrag.ingestion.chunker import Section, StructureAwareChunker


def _word_tokens(text: str) -> int:
    """Cheap whitespace token count used by tests to keep them dependency-free."""
    return len(text.split())


def _make_chunker(target_tokens: int = 512) -> StructureAwareChunker:
    return StructureAwareChunker(target_tokens=target_tokens, token_counter=_word_tokens)


class TestStructureAwareChunker:
    def test_short_section_becomes_one_chunk(self):
        sections = [Section(heading_path=["Intro"], text="hello world", page=1)]
        chunks = _make_chunker().chunk(sections)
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
        chunks = _make_chunker().chunk(sections)
        assert [c.heading_path for c in chunks] == [["A"], ["B"]]
        assert [c.page for c in chunks] == [1, 2]

    def test_long_section_splits_on_paragraphs(self):
        """A section over target_tokens splits at paragraph boundaries first."""
        para_a = " ".join(["a"] * 300)
        para_b = " ".join(["b"] * 300)
        sections = [Section(heading_path=["S"], text=f"{para_a}\n\n{para_b}", page=1)]
        chunks = _make_chunker(target_tokens=400).chunk(sections)
        # 600 words total > 400, paragraph split yields two chunks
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
        chunks = _make_chunker(target_tokens=250).chunk(sections)
        # 3 × 100 = 300 words; first two merge (200 <= 250), third spills to second chunk
        assert len(chunks) == 2
        assert chunks[0].token_count == 200
        assert chunks[1].token_count == 100

    def test_paragraph_larger_than_target_splits_on_sentences(self):
        sentence = "the quick brown fox jumps over the lazy dog. "
        long_para = (sentence * 50).strip()  # ~450 words, single paragraph
        sections = [Section(heading_path=["S"], text=long_para, page=1)]
        chunks = _make_chunker(target_tokens=100).chunk(sections)
        assert len(chunks) >= 2
        # Each chunk is non-empty and under (or close to) the target.
        assert all(c.token_count > 0 for c in chunks)
        assert all(c.token_count <= 100 for c in chunks)

    def test_chunk_ids_are_stable_and_unique(self):
        sections = [
            Section(heading_path=["A"], text="x y", page=1),
            Section(heading_path=["B"], text="x y", page=2),
        ]
        chunks = _make_chunker().chunk(sections)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))
        # Stability: same input -> same ids.
        chunks2 = _make_chunker().chunk(sections)
        assert [c.chunk_id for c in chunks2] == ids

    def test_empty_section_is_skipped(self):
        sections = [
            Section(heading_path=["A"], text="", page=1),
            Section(heading_path=["B"], text="hi", page=1),
        ]
        chunks = _make_chunker().chunk(sections)
        assert [c.heading_path for c in chunks] == [["B"]]

    def test_provenance_carries_source_path(self):
        sections = [Section(heading_path=["S"], text="hello", page=3)]
        chunks = _make_chunker().chunk(sections, source_path="/abs/file.pdf")
        assert chunks[0].source_path == "/abs/file.pdf"
        assert chunks[0].page == 3
