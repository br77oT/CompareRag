"""Tests for the Docling section walker in :mod:`benchrag.ingestion.document_processor`.

Slice 16's hover-to-source feature depends on chunks carrying a top-left-origin
bbox propagated from Docling's native PDF provenance (which is BOTTOMLEFT).
The walker needs the per-page height to do that conversion, and Docling
exposes it on ``doc.pages[page_no].size.height`` — NOT on each ``prov`` entry.
The regression here would be every chunk silently losing its bbox.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from benchrag.ingestion.document_processor import _sections_from_docling


def _fake_doc(items, page_heights):
    """Build a Docling-shaped duck for :func:`_sections_from_docling`.

    ``items`` is a sequence of objects already shaped like ``DocItem``
    (with ``text``, ``label``, ``prov``). ``page_heights`` maps page
    number to height — the real Docling document exposes this on
    ``doc.pages[page_no].size.height``.
    """
    pages = {
        n: SimpleNamespace(size=SimpleNamespace(width=595.0, height=h))
        for n, h in page_heights.items()
    }
    return SimpleNamespace(texts=items, pages=pages)


def _fake_item(text, *, label="paragraph", bbox=None, page=1):
    prov = [SimpleNamespace(bbox=bbox, page_no=page)] if bbox is not None else []
    return SimpleNamespace(text=text, label=label, prov=prov)


class TestBboxNormalisation:
    """The walker must convert Docling's BOTTOMLEFT bboxes to TOPLEFT.

    Without this, every real-PDF ingest produces ``bbox=None`` chunks and
    the citation hover falls back to text for every chip.
    """

    def test_bottomleft_bbox_becomes_topleft(self):
        bbox_mod = pytest.importorskip("docling_core.types.doc.base")
        bl = bbox_mod.BoundingBox(
            l=43.2, t=667.1, r=244.9, b=656.4,
            coord_origin=bbox_mod.CoordOrigin.BOTTOMLEFT,
        )
        doc = _fake_doc(
            items=[_fake_item("Computing Machinery and Intelligence", bbox=bl, page=1)],
            page_heights={1: 792.0},
        )

        sections = _sections_from_docling(doc)

        assert len(sections) == 1
        section = sections[0]
        assert section.bbox is not None, (
            "BOTTOMLEFT bbox was dropped — the walker did not look up the page "
            "height from doc.pages."
        )
        x0, y0, x1, y1 = section.bbox
        # In top-left origin, the title sits near the top of the page (y0 small),
        # not near the bottom (y0 close to page_height).
        assert x1 > x0 and y1 > y0
        assert y0 < 200, f"expected title near top in top-left coords, got y0={y0}"

    def test_missing_page_height_keeps_bbox_none(self):
        """Defensive: if the doc has no page metadata, the bbox path stays
        on the safe side (None) rather than emitting a geometrically
        wrong bbox that would render the wrong region."""
        bbox_mod = pytest.importorskip("docling_core.types.doc.base")
        bl = bbox_mod.BoundingBox(
            l=10.0, t=700.0, r=100.0, b=680.0,
            coord_origin=bbox_mod.CoordOrigin.BOTTOMLEFT,
        )
        doc = _fake_doc(
            items=[_fake_item("body text", bbox=bl, page=1)],
            page_heights={},
        )

        sections = _sections_from_docling(doc)

        assert sections[0].bbox is None

    def test_topleft_bbox_passes_through(self):
        """Pre-converted TOPLEFT bboxes shouldn't be re-flipped."""
        bbox_mod = pytest.importorskip("docling_core.types.doc.base")
        tl = bbox_mod.BoundingBox(
            l=43.2, t=124.9, r=244.9, b=135.6,
            coord_origin=bbox_mod.CoordOrigin.TOPLEFT,
        )
        doc = _fake_doc(
            items=[_fake_item("heading", bbox=tl, page=1)],
            page_heights={1: 792.0},
        )

        section = _sections_from_docling(doc)[0]

        assert section.bbox is not None
        x0, y0, x1, y1 = section.bbox
        assert (x0, y0, x1, y1) == pytest.approx((43.2, 124.9, 244.9, 135.6))
