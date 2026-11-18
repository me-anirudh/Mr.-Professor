"""Extraction, classification, normalisation and structuring on synthetic PDFs."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pymupdf
import pytest

from rag_papers.ingest import extract as ex
from rag_papers.ingest.classify import classify_blocks
from rag_papers.ingest.config import load_ingest_config
from rag_papers.ingest.discover import discover
from rag_papers.ingest.normalize import join_lines, normalize_chars, normalize_document
from rag_papers.ingest.structure import _numbering, build_structure

BODY = "Reward models can be exploited by policies that find unintended shortcuts in training."


def _page(doc, items):
    page = doc.new_page(width=612, height=792)
    for x, y, text, size, font in items:
        page.insert_text((x, y), text, fontsize=size, fontname=font)
    return page


def _paper(path: Path, outline: bool = True) -> Path:
    doc = pymupdf.open()
    p1 = _page(
        doc,
        [
            (72, 40, "Running header of the paper", 8, "helv"),
            (72, 90, "A Synthetic Study", 18, "hebo"),
            (72, 130, "Abstract", 12, "hebo"),
            (
                72,
                150,
                "We study reward hacking in a synthetic setting and report results for",
                10,
                "helv",
            ),
            (72, 164, "several configurations of the training proce-", 10, "helv"),
            (72, 178, "dure with careful evaluation.", 10, "helv"),
            (72, 210, "1 Introduction", 12, "hebo"),
            (72, 230, BODY, 10, "helv"),
            (520, 760, "1", 9, "helv"),
        ],
    )
    p1.insert_text((72, 300), "Table 1: Main results across settings.", fontsize=9)
    y0 = 320
    for r in range(4):
        for c in range(3):
            p1.draw_rect(pymupdf.Rect(72 + c * 120, y0 + r * 20, 192 + c * 120, y0 + 20 + r * 20))
            p1.insert_text((76 + c * 120, y0 + 14 + r * 20), f"cell {r}{c}", fontsize=9)
    _page(
        doc,
        [
            (72, 40, "Running header of the paper", 8, "helv"),
            (72, 90, "2 Method", 12, "hebo"),
            (72, 110, BODY, 10, "helv"),
            (72, 140, "Figure 1: Overview of the method.", 9, "helv"),
            (72, 180, "3 Conclusion", 12, "hebo"),
            (72, 200, BODY, 10, "helv"),
            (520, 760, "2", 9, "helv"),
        ],
    )
    _page(
        doc,
        [
            (72, 40, "Running header of the paper", 8, "helv"),
            (72, 90, "References", 12, "hebo"),
            (72, 110, "[1] A. Author. A paper about reward models. 2020.", 9, "helv"),
            (72, 160, "A Proofs", 12, "hebo"),
            (72, 180, BODY, 10, "helv"),
            (520, 760, "3", 9, "helv"),
        ],
    )
    if outline:
        doc.set_toc(
            [
                [1, "1 Introduction", 1],
                [1, "2 Method", 2],
                [1, "3 Conclusion", 2],
                [1, "A Proofs", 3],
            ]
        )
    doc.save(path)
    return path


def _run(path: Path, **cfg_overrides):
    src = next(f for f in discover(path.parent.parent) if f.source_path.endswith(path.name))
    doc = ex.extract_pdf(src, load_ingest_config(**cfg_overrides))
    c = classify_blocks(doc)
    normalize_document(doc)
    s = build_structure(doc, c["body_font_size"])
    return doc, c, s


@pytest.fixture()
def paper(tmp_path: Path) -> Path:
    return (
        _paper(tmp_path / "2401.00001" / "paper.pdf")
        if (tmp_path / "2401.00001").mkdir() is None
        else None
    )


def test_normalize_chars_preserves_math() -> None:
    stats: Counter = Counter()
    out = normalize_chars("eﬃcient Man´e x² ℝ a­b", stats)
    assert out == "efficient Mané x² ℝ ab"
    assert stats["ligatures"] == 1 and stats["detached_diacritics"] == 1


@pytest.mark.parametrize(
    ("lines", "vocab", "expected"),
    [
        (["the proce-", "dure works"], {}, "the procedure works"),
        (["a state-of-", "the-art model"], {}, "a state-of-the-art model"),
        (["self-", "supervised"], {"self-supervised": 3}, "self-supervised"),
        (["re-", "ward"], {"reward": 5}, "reward"),
        (["end of line", "Next sentence"], {}, "end of line Next sentence"),
    ],
)
def test_join_lines_dehyphenation(lines, vocab, expected) -> None:
    assert join_lines(lines, Counter(vocab), Counter()) == expected


def test_numbering_schemes() -> None:
    assert _numbering("3.1 Method") == ("arabic", 2)
    assert _numbering("IV. DEFENSE MECHANISMS") == ("roman", 1)
    assert _numbering("I. Autonomous Agent Threats") == ("letter", 1)
    assert _numbering("A.2 Proofs") == ("letter", 2)
    assert _numbering("Introduction") is None


def test_pipeline_stages_on_synthetic_paper(paper: Path) -> None:
    doc, c, s = _run(paper)
    types = Counter(b.block_type for b in doc.blocks)
    assert doc.page_count == 3 and doc.pdf_class == "digital"
    assert all(p.extractor == "pymupdf-dict" and p.gate_passed for p in doc.pages)
    # margins: repeating header + page numbers excluded but kept
    margins = [b for b in doc.blocks if b.block_type == "margin"]
    assert len(margins) == 6 and all(b.text == "" and b.raw_text for b in margins)
    # table detected with cell text; covered blocks kept as table_cell
    table = next(b for b in doc.blocks if b.block_type == "table")
    assert "cell 21" in table.text and "|---|" in table.text
    assert types["table_cell"] >= 1
    assert types["caption"] == 2
    # de-hyphenation inside the abstract paragraph
    assert any("training procedure with" in b.text for b in doc.blocks)
    # structure: outline + canonical headings, references and appendix typed
    assert s["heading_source"] == "outline" and s["outline_matched"] == 4
    by_heading = {x.heading: x for x in doc.sections}
    assert by_heading["Abstract"].section_type == "abstract"
    assert by_heading["References"].section_type == "references"
    assert by_heading["A Proofs"].section_type == "appendix"
    assert types["reference"] == 1
    # provenance: every block has a page and a section
    assert all(b.section_index is not None and b.page_number >= 1 for b in doc.blocks)
    assert [b.doc_ordinal for b in doc.blocks] == list(range(len(doc.blocks)))


def test_heuristic_headings_without_outline(tmp_path: Path) -> None:
    (tmp_path / "2401.00002").mkdir()
    doc, _, s = _run(_paper(tmp_path / "2401.00002" / "paper.pdf", outline=False))
    assert s["heading_source"] == "font_heuristic"
    headings = [x.heading for x in doc.sections]
    assert {"1 Introduction", "2 Method", "3 Conclusion", "References", "A Proofs"} <= set(headings)


def test_gate_failure_uses_fallback_and_warns(paper: Path, monkeypatch) -> None:
    monkeypatch.setattr(ex, "_dict_blocks", lambda page, pno: [])  # simulate structured loss
    src = next(f for f in discover(paper.parent.parent))
    doc = ex.extract_pdf(src, load_ingest_config())
    assert {p.extractor for p in doc.pages} <= {"pymupdf-text", "pypdf"}
    assert not any(p.gate_passed for p in doc.pages)
    assert sum(w.code == "fallback_extractor" for w in doc.warnings) == 3
    assert any("Reward models" in b.raw_text for b in doc.blocks)  # text not lost


def test_image_only_page_is_ocred(tmp_path: Path) -> None:
    text_pdf = pymupdf.open()
    tp = text_pdf.new_page(width=400, height=200)
    tp.insert_text((20, 100), "Superposition features", fontsize=28)
    pix = tp.get_pixmap(dpi=150)
    doc = pymupdf.open()
    doc.new_page(width=612, height=792).insert_text((72, 72), BODY, fontsize=10)
    img_page = doc.new_page(width=612, height=792)
    img_page.insert_image(pymupdf.Rect(72, 72, 472, 272), pixmap=pix)
    (tmp_path / "2401.00003").mkdir()
    path = tmp_path / "2401.00003" / "paper.pdf"
    doc.save(path)
    src = next(f for f in discover(tmp_path))
    out = ex.extract_pdf(src, load_ingest_config())
    assert out.pages[1].page_class == "image_only" and out.pdf_class == "mixed"
    ocr = " ".join(b.raw_text for b in out.blocks if b.block_type == "ocr_text")
    assert "Superposition" in ocr
    assert any(w.code == "ocr_applied" for w in out.warnings)
    disabled = ex.extract_pdf(src, load_ingest_config(ocr_enabled=False))
    assert any(w.code == "unreadable_page" for w in disabled.warnings)


def test_corrupted_pdf_raises_extraction_error(tmp_path: Path) -> None:
    (tmp_path / "2401.00004").mkdir()
    bad = tmp_path / "2401.00004" / "paper.pdf"
    bad.write_bytes(b"%PDF-1.7\n garbage without objects")
    src = next(f for f in discover(tmp_path))
    with pytest.raises(ex.ExtractionError):
        ex.extract_pdf(src, load_ingest_config())


def test_bare_page_numbers_near_margin_are_margins() -> None:
    from rag_papers.ingest.classify import classify_blocks
    from rag_papers.ingest.models import Block, ExtractedDocument, PageInfo, SourceFile

    src = SourceFile("x.pdf", "x.pdf", "pdf", "pdf", 1, "h", None, "discovered")
    pages = [
        PageInfo(i, 600, 800, "pymupdf-dict", 100, 100, 0, 0, 0, "text", True, "") for i in (1, 2)
    ]
    blocks = [
        Block(1, "Body text of the paper. " * 5, bbox=(50, 300, 550, 400), font_size=10),
        Block(1, "22", bbox=(295, 715, 305, 725), font_size=10),  # 89-91 % of the height
        Block(2, "23", bbox=(295, 70, 305, 80), font_size=10),  # 9-10 %
        Block(2, "42", bbox=(295, 400, 305, 410), font_size=10),  # mid-page: not a margin
    ]
    doc = ExtractedDocument(src, 2, "digital", pages, blocks, [], {})
    classify_blocks(doc)
    assert [b.block_type for b in blocks] == ["paragraph", "margin", "margin", "paragraph"]


def test_checklist_heading_missing_from_outline_is_template(tmp_path: Path) -> None:
    """A bold 'NeurIPS Paper Checklist' block inside the appendix, absent from the outline,
    starts a template section (excluded from default retrieval)."""
    (tmp_path / "2401.00005").mkdir()
    path = _paper(tmp_path / "2401.00005" / "paper.pdf")
    doc = pymupdf.open(path)
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 90), "NeurIPS Paper Checklist", fontsize=12, fontname="hebo")
    q = "Do the main claims made in the abstract and introduction accurately reflect the paper?"
    page.insert_text((72, 110), q, fontsize=10, fontname="helv")
    doc.saveIncr()
    doc.close()
    d, _, _ = _run(path)
    sec = next(x for x in d.sections if x.heading == "NeurIPS Paper Checklist")
    assert sec.section_type == "template" and sec.heading_source == "canonical"
    question = next(b for b in d.blocks if b.text.startswith("Do the main claims"))
    assert d.sections[question.section_index].section_type == "template"
    proofs = next(b for b in d.blocks if b.text == BODY and b.page_number == 3)
    assert d.sections[proofs.section_index].section_type == "appendix"  # before it: unchanged
