"""Tests for the PDF region renderer.

Slice 16 ships a small pure-function renderer that uses pypdfium2 (already
in the venv via Docling) to rasterise a bbox region of a PDF page into a
PNG with a content-addressed disk cache. The cache key is
``sha1(doc_id|page|bbox)`` so the same hover never re-renders.
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from benchrag.documents.regions import (
    cache_path_for,
    render_pdf_region,
    render_with_cache,
)


def _is_png(data: bytes) -> bool:
    return data[:8] == b"\x89PNG\r\n\x1a\n"


def _png_dimensions(data: bytes) -> tuple[int, int]:
    assert _is_png(data)
    # PNG IHDR chunk: 8-byte signature + 4-byte length + 4-byte type ("IHDR")
    # + 4-byte width + 4-byte height (big-endian uint32 each).
    width, height = struct.unpack(">II", data[16:24])
    return width, height


@pytest.fixture
def tiny_pdf(tmp_path: Path) -> Path:
    """Generate a 1-page 200x100-point PDF on the fly using pypdfium2."""
    pdfium = pytest.importorskip("pypdfium2")
    pdf = pdfium.PdfDocument.new()
    pdf.new_page(200, 100)
    out = tmp_path / "tiny.pdf"
    pdf.save(str(out))
    pdf.close()
    return out


class TestCachePathFor:
    def test_cache_path_is_deterministic_per_input(self, tmp_path):
        a = cache_path_for("docabc", 1, [0.0, 0.0, 10.0, 20.0], root=tmp_path)
        b = cache_path_for("docabc", 1, [0.0, 0.0, 10.0, 20.0], root=tmp_path)
        assert a == b

    def test_different_bbox_yields_different_path(self, tmp_path):
        a = cache_path_for("docabc", 1, [0.0, 0.0, 10.0, 20.0], root=tmp_path)
        b = cache_path_for("docabc", 1, [0.0, 0.0, 11.0, 20.0], root=tmp_path)
        assert a != b

    def test_different_page_yields_different_path(self, tmp_path):
        a = cache_path_for("docabc", 1, [0.0, 0.0, 10.0, 20.0], root=tmp_path)
        b = cache_path_for("docabc", 2, [0.0, 0.0, 10.0, 20.0], root=tmp_path)
        assert a != b

    def test_cache_path_ends_with_png(self, tmp_path):
        p = cache_path_for("docabc", 1, [0.0, 0.0, 10.0, 20.0], root=tmp_path)
        assert p.suffix == ".png"


class TestRenderPdfRegion:
    def test_returns_png_bytes_for_a_real_pdf(self, tiny_pdf):
        # Bbox covers the top-left quarter (in top-left-origin coordinates).
        data = render_pdf_region(str(tiny_pdf), page=1, bbox=[0.0, 0.0, 100.0, 50.0])
        assert _is_png(data)
        w, h = _png_dimensions(data)
        assert w > 0 and h > 0

    def test_full_page_bbox_renders_full_page(self, tiny_pdf):
        # Bbox covers the whole page (200x100 PDF units, top-left origin).
        full = render_pdf_region(str(tiny_pdf), page=1, bbox=[0.0, 0.0, 200.0, 100.0])
        # A quarter-page crop should be strictly narrower / shorter.
        quarter = render_pdf_region(
            str(tiny_pdf), page=1, bbox=[0.0, 0.0, 100.0, 50.0]
        )
        fw, fh = _png_dimensions(full)
        qw, qh = _png_dimensions(quarter)
        assert qw < fw and qh < fh

    def test_missing_file_raises_filenotfound(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            render_pdf_region(str(tmp_path / "nope.pdf"), page=1, bbox=[0, 0, 1, 1])

    def test_bbox_out_of_bounds_raises_valueerror(self, tiny_pdf):
        # bbox must be within page (page is 200x100).
        with pytest.raises(ValueError):
            render_pdf_region(str(tiny_pdf), page=1, bbox=[-1, 0, 50, 50])
        with pytest.raises(ValueError):
            render_pdf_region(str(tiny_pdf), page=1, bbox=[0, 0, 999, 999])

    def test_invalid_page_raises_valueerror(self, tiny_pdf):
        with pytest.raises(ValueError):
            render_pdf_region(str(tiny_pdf), page=5, bbox=[0, 0, 10, 10])


class TestRenderWithCache:
    def test_first_call_renders_and_writes_cache(self, tiny_pdf, tmp_path):
        out = render_with_cache(
            doc_id="docabc",
            pdf_path=str(tiny_pdf),
            page=1,
            bbox=[0.0, 0.0, 100.0, 50.0],
            cache_root=tmp_path,
        )
        assert out.exists()
        assert _is_png(out.read_bytes())

    def test_second_call_reuses_cache_and_does_not_re_render(
        self, tiny_pdf, tmp_path, monkeypatch
    ):
        # First call populates the cache.
        first = render_with_cache(
            doc_id="docabc",
            pdf_path=str(tiny_pdf),
            page=1,
            bbox=[0.0, 0.0, 100.0, 50.0],
            cache_root=tmp_path,
        )
        mtime = first.stat().st_mtime

        # If the cache is used, the underlying renderer must not run again.
        calls = []

        def boom(*args, **kwargs):
            calls.append(args)
            raise AssertionError("render_pdf_region should not be called when cached")

        monkeypatch.setattr(
            "benchrag.documents.regions.render_pdf_region", boom
        )

        second = render_with_cache(
            doc_id="docabc",
            pdf_path=str(tiny_pdf),
            page=1,
            bbox=[0.0, 0.0, 100.0, 50.0],
            cache_root=tmp_path,
        )
        assert second == first
        assert second.stat().st_mtime == mtime
        assert calls == []
