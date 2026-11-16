"""Shared fixtures: synthetic PDFs generated on the fly (no real papers in tests)."""

from __future__ import annotations

from pathlib import Path

import pytest

pymupdf = pytest.importorskip("pymupdf")


def make_pdf(path: Path, pages: list[list[tuple[str, float]]], toc=None, metadata=None) -> Path:
    """Write a PDF. Each page is a list of (text, fontsize) lines placed top-down."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page(width=612, height=792)
        y = 72.0
        for text, size in lines:
            page.insert_text((72, y), text, fontsize=size, fontname="helv")
            y += size * 1.6
    if toc:
        doc.set_toc(toc)
    if metadata:
        doc.set_metadata(metadata)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture()
def pdf_factory():
    return make_pdf
