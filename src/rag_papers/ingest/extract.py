"""Page-level PDF extraction with quality gates, extractor fallback, selective OCR and tables.

Per page (ARCHITECTURE.md §6, DR-1..DR-6):
1. PyMuPDF plain text (`get_text("text")`) gives the reference character count.
2. PyMuPDF structured blocks (`get_text("dict")`) give native-order blocks with fonts/bboxes.
3. Quality gate: structured/plain >= 0.5, single-char-line ratio <= 0.5, garbage <= 0.01.
   Failing pages are re-extracted with the best of PyMuPDF plain text / pypdf.
4. Pages with no text layer and >= 50 % image coverage are OCR'd (RapidOCR), page-level only.
5. Pages with a table caption get `find_tables`; table text is stored once as Markdown and
   the covered blocks are kept but typed `table_cell` (excluded from chunks, not deleted).
Every decision that loses or substitutes content is recorded as an IngestWarning.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

from rag_papers.ingest.config import IngestConfig
from rag_papers.ingest.models import Block, ExtractedDocument, IngestWarning, PageInfo, SourceFile
from rag_papers.profiling.pdf_profile import (
    ARXIV_STAMP,
    BOLD_FONT,
    CONTROL,
    MATH_FONT,
    MONO_FONT,
    PRIVATE_USE,
    TABLE_CAPTION,
)

pymupdf.TOOLS.mupdf_display_errors(False)


def limit_layout_threads(threads: int) -> bool:
    """Cap ONNX Runtime threads used by PyMuPDF's layout model (called by find_tables).

    Each InferenceSession defaults to one intra-op thread per physical core; with N worker
    processes that oversubscribes the CPU N-fold (measured: a 34 s paper took 249 s under
    8 workers). Patches pymupdf.layout's session factory in *this* process. Returns False if
    the layout package is absent (then there is nothing to limit).
    """
    try:
        import sys

        import onnxruntime as ort
        from pymupdf.layout.onnx import common_util
    except ImportError:
        return False

    def make_session(model_path, providers=None):
        so = ort.SessionOptions()
        so.enable_cpu_mem_arena = False  # as upstream
        so.intra_op_num_threads = max(1, threads)
        so.inter_op_num_threads = 1
        return ort.InferenceSession(model_path, sess_options=so, providers=providers)

    common_util.make_session = make_session
    for name, mod in list(sys.modules.items()):  # modules that imported it by name
        if name.startswith("pymupdf.layout") and getattr(mod, "make_session", None):
            mod.make_session = make_session
    return True


class ExtractionError(RuntimeError):
    """The file cannot be processed at all (corrupt, encrypted, zero pages)."""


def _nonspace(text: str) -> int:
    return len(re.sub(r"\s", "", text))


def _single_char_ratio(text: str) -> float:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return sum(len(ln) == 1 for ln in lines) / len(lines) if lines else 0.0


def _garbage_ratio(text: str) -> float:
    n = _nonspace(text)
    bad = text.count("�") + len(PRIVATE_USE.findall(text)) + len(CONTROL.findall(text))
    return bad / n if n else 0.0


def _image_coverage(page: pymupdf.Page) -> float:
    area = page.rect.width * page.rect.height or 1.0
    covered = 0.0
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"]) & page.rect
        if not r.is_empty:
            covered += r.width * r.height
    return min(1.0, covered / area)


def _dict_blocks(page: pymupdf.Page, pno: int) -> list[Block]:
    blocks: list[Block] = []
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        lines, sizes, n_chars, bold, math, mono, rotated, italic = [], {}, 0, 0, 0, 0, 0, 0
        for ln in b["lines"]:
            text = "".join(s["text"] for s in ln["spans"])
            if not text.strip():
                continue
            dx, dy = ln["dir"]
            if not (abs(dx - 1) < 1e-3 and abs(dy) < 1e-3):
                rotated += 1
            lines.append(text)
            for s in ln["spans"]:
                k = len(s["text"].strip())
                n_chars += k
                sizes[round(s["size"], 1)] = sizes.get(round(s["size"], 1), 0) + k
                if (s["flags"] & 16) or BOLD_FONT.search(s["font"]):
                    bold += k
                if (s["flags"] & 2) or re.search(r"Ital|Oblique", s["font"]):
                    italic += k
                if MATH_FONT.search(s["font"]):
                    math += k
                if MONO_FONT.search(s["font"]):
                    mono += k
        if not lines or not n_chars:
            continue
        blocks.append(
            Block(
                page_number=pno,
                raw_text="\n".join(lines),
                extractor="pymupdf-dict",
                bbox=tuple(round(v, 2) for v in b["bbox"]),
                font_size=max(sizes, key=sizes.get),
                is_bold=bold > 0.6 * n_chars,
                is_italic=italic > 0.8 * n_chars,
                math_ratio=round(math / n_chars, 3),
                mono_ratio=round(mono / n_chars, 3),
                rotated=rotated == len(lines),
                metadata={"max_font_size": max(sizes), "lines": len(lines)},
            )
        )
    return blocks


def _text_blocks(text: str, pno: int, extractor: str) -> list[Block]:
    """Blocks from unstructured fallback text: split on blank lines, then long runs at
    sentence-final line ends. No bbox/font information exists for these."""
    out: list[Block] = []
    for para in re.split(r"\n\s*\n", text):
        lines = [ln.rstrip() for ln in para.splitlines() if ln.strip()]
        cur: list[str] = []
        for ln in lines:
            cur.append(ln)
            if sum(map(len, cur)) > 1200 and re.search(r"[.!?:]\s*$", ln):
                out.append(Block(page_number=pno, raw_text="\n".join(cur), extractor=extractor))
                cur = []
        if cur:
            out.append(Block(page_number=pno, raw_text="\n".join(cur), extractor=extractor))
    return out


_OCR_ENGINE = None


def _ocr_blocks(page: pymupdf.Page, pno: int, dpi: int) -> list[Block]:
    global _OCR_ENGINE
    import numpy as np
    from rapidocr import RapidOCR

    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR()
    pix = page.get_pixmap(dpi=dpi)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3]
    res = _OCR_ENGINE(img)
    scale = 72.0 / dpi
    blocks = []
    for box, txt, score in zip(
        res.boxes if res.boxes is not None else [], res.txts or [], res.scores or [], strict=False
    ):
        xs = [p[0] * scale for p in box]
        ys = [p[1] * scale for p in box]
        blocks.append(
            Block(
                page_number=pno,
                raw_text=str(txt),
                block_type="ocr_text",
                extractor="rapidocr",
                bbox=(round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)),
                metadata={"ocr_confidence": round(float(score), 3)},
            )
        )
    blocks.sort(key=lambda b: (round(b.bbox[1] / 6), b.bbox[0]))  # rows, then left to right
    return blocks


def _words_in(words: list, rect: pymupdf.Rect) -> str:
    """Words (from one page.get_text('words') call) whose centre lies in `rect`, in reading
    order. Replaces per-cell get_textbox, which re-scans the whole page each call."""
    inside = [
        w
        for w in words
        if rect.x0 <= (w[0] + w[2]) / 2 <= rect.x1 and rect.y0 <= (w[1] + w[3]) / 2 <= rect.y1
    ]
    inside.sort(key=lambda w: (w[5], w[6], w[7]))  # block, line, word number
    return " ".join(w[4] for w in inside)


def _table_markdown(page: pymupdf.Page, tab, words: list) -> str:
    """Markdown with word-aware cell text (find_tables' own cell extraction drops inter-word
    spaces in PDFs that position words without space glyphs)."""
    rows = []
    for row in tab.rows:
        cells = []
        for c in row.cells:
            text = _words_in(words, pymupdf.Rect(c)) if c else ""
            cells.append(text.replace("|", "\\|"))
        rows.append(cells)
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _apply_tables(
    page: pymupdf.Page, pno: int, blocks: list[Block], warnings: list[IngestWarning]
) -> list[Block]:
    try:
        tables = page.find_tables().tables
    except Exception as exc:  # noqa: BLE001 - recorded, page continues without tables
        warnings.append(
            IngestWarning(
                "extract",
                "table_detection_failed",
                f"find_tables failed: {type(exc).__name__}: {exc}",
                page_number=pno,
            )
        )
        return blocks
    words = page.get_text("words") if tables else []
    for tab in tables:
        if tab.row_count < 2 or tab.col_count < 2:
            continue
        try:
            md = _table_markdown(page, tab, words)
        except Exception as exc:  # noqa: BLE001
            warnings.append(
                IngestWarning("extract", "table_markdown_failed", str(exc), page_number=pno)
            )
            continue
        tb = pymupdf.Rect(tab.bbox)
        # Reading-order text of the table region, kept alongside the Markdown: borderless
        # tables can have imperfect row segmentation, and this guarantees no words are lost.
        linear = _words_in(words, tb)
        covered = []
        for i, b in enumerate(blocks):
            if b.bbox is None:
                continue
            r = pymupdf.Rect(b.bbox)
            inter = r & tb
            if not inter.is_empty and r.get_area() and inter.get_area() / r.get_area() >= 0.6:
                covered.append(i)
        for i in covered:
            blocks[i].block_type = "table_cell"
        table_block = Block(
            page_number=pno,
            raw_text=md,
            block_type="table",
            extractor="pymupdf-find_tables",
            bbox=tuple(round(v, 2) for v in tab.bbox),
            metadata={
                "rows": tab.row_count,
                "cols": tab.col_count,
                "covered_blocks": len(covered),
                "linear_text": linear,
            },
        )
        pos = covered[0] if covered else len(blocks)
        blocks.insert(pos, table_block)
    return blocks


def extract_pdf(src: SourceFile, cfg: IngestConfig) -> ExtractedDocument:
    """Extract one PDF. Raises ExtractionError if the file cannot be processed at all."""
    path = Path(src.abs_path)
    try:
        doc = pymupdf.open(path)
    except Exception as exc:  # noqa: BLE001 - classify any open failure
        raise ExtractionError(f"cannot open PDF: {type(exc).__name__}: {exc}") from exc
    with doc:
        if doc.needs_pass:
            raise ExtractionError("PDF is encrypted")
        if doc.page_count == 0:
            raise ExtractionError("PDF has no pages")
        g = cfg.gate
        warnings: list[IngestWarning] = []
        pages: list[PageInfo] = []
        all_blocks: list[Block] = []
        pypdf_reader = None
        mupdf_msgs: dict[str, list[int]] = {}  # aggregated per document
        for pno in range(1, doc.page_count + 1):
            pymupdf.TOOLS.reset_mupdf_warnings()
            page = doc[pno - 1]
            plain = page.get_text("text")
            plain_chars = _nonspace(plain)
            blocks = _dict_blocks(page, pno)
            structured_chars = sum(_nonspace(b.raw_text) for b in blocks)
            single = _single_char_ratio(plain)
            garbage = _garbage_ratio(plain)
            coverage = _image_coverage(page)
            page_class = "text"
            if plain_chars < g.min_text_chars:
                page_class = (
                    "image_only" if coverage >= g.min_image_coverage else "blank_or_minimal"
                )
            extractor = "pymupdf-dict"
            raw_page_text = plain
            gate_passed = True
            if page_class == "text":
                # Applies to every page with a text layer: a short page whose structured
                # text vanished must not pass silently.
                struct_ok = structured_chars >= g.min_structured_ratio * plain_chars
                frag_ok = single <= g.max_single_char_line_ratio
                if not (struct_ok and frag_ok):
                    gate_passed = False
                    if pypdf_reader is None:
                        import pypdf

                        pypdf_reader = pypdf.PdfReader(str(path), strict=False)
                    try:
                        pyp = pypdf_reader.pages[pno - 1].extract_text() or ""
                    except Exception as exc:  # noqa: BLE001
                        pyp = ""
                        warnings.append(
                            IngestWarning("extract", "pypdf_failed", str(exc), page_number=pno)
                        )
                    candidates = [("pymupdf-text", plain), ("pypdf", pyp)]
                    best_name, best_text = min(
                        candidates, key=lambda c: (_single_char_ratio(c[1]), -_nonspace(c[1]))
                    )
                    blocks = _text_blocks(best_text, pno, best_name)
                    extractor, raw_page_text = best_name, best_text
                    reason = (
                        []
                        if struct_ok
                        else [f"structured extraction saw {structured_chars}/{plain_chars} chars"]
                    )
                    if not frag_ok:
                        reason.append(f"single-char-line ratio {single:.2f}")
                    warnings.append(
                        IngestWarning(
                            "extract",
                            "fallback_extractor",
                            f"quality gate failed ({'; '.join(reason)}); used {best_name}",
                            page_number=pno,
                        )
                    )
                    if _single_char_ratio(best_text) > g.max_single_char_line_ratio or re.search(
                        r"(?:\b\w\b ){6,}", best_text
                    ):
                        warnings.append(
                            IngestWarning(
                                "extract",
                                "degraded_text",
                                "fallback text is still fragmented or has broken word spacing",
                                page_number=pno,
                            )
                        )
                if garbage > g.max_garbage_ratio:
                    gate_passed = False
                    warnings.append(
                        IngestWarning(
                            "extract",
                            "high_garbage_ratio",
                            f"garbage-glyph ratio {garbage:.4f} (math symbols without Unicode "
                            "mapping); kept as extracted",
                            page_number=pno,
                        )
                    )
                has_table_caption = any(
                    TABLE_CAPTION.match(ln.strip()) for ln in plain.splitlines()
                )
                if cfg.tables_enabled and has_table_caption and extractor == "pymupdf-dict":
                    blocks = _apply_tables(page, pno, blocks, warnings)
            elif page_class == "image_only":
                if cfg.ocr_enabled:
                    try:
                        existing = {re.sub(r"\s+", " ", b.raw_text).strip() for b in blocks}
                        ocr = [
                            b
                            for b in _ocr_blocks(page, pno, cfg.ocr_dpi)
                            if re.sub(r"\s+", " ", b.raw_text).strip() not in existing
                        ]
                        blocks = blocks + ocr  # keep the (small) text layer, add OCR lines
                        extractor = "rapidocr"
                        raw_page_text = "\n".join(b.raw_text for b in blocks)
                        warnings.append(
                            IngestWarning(
                                "extract",
                                "ocr_applied",
                                f"near-empty text layer ({plain_chars} chars, {coverage:.0%} image)"
                                f"; OCR recovered {len(ocr)} lines",
                                severity="info",
                                page_number=pno,
                            )
                        )
                    except Exception as exc:  # noqa: BLE001
                        warnings.append(
                            IngestWarning(
                                "extract",
                                "ocr_failed",
                                f"{type(exc).__name__}: {exc}",
                                severity="error",
                                page_number=pno,
                            )
                        )
                        gate_passed = False
                else:
                    gate_passed = False
                    warnings.append(
                        IngestWarning(
                            "extract",
                            "unreadable_page",
                            "image-only page and OCR is disabled; page text is empty",
                            page_number=pno,
                        )
                    )
            else:
                warnings.append(
                    IngestWarning(
                        "extract",
                        "blank_page",
                        f"page has {plain_chars} text chars and {coverage:.0%} image coverage",
                        severity="info",
                        page_number=pno,
                    )
                )
            for w in pymupdf.TOOLS.mupdf_warnings().splitlines():
                key = re.sub(r"\d+ 0 R|'[^']*'", "…", w.strip())
                if key and not key.startswith("..."):
                    mupdf_msgs.setdefault(key, []).append(pno)
            pages.append(
                PageInfo(
                    page_number=pno,
                    width=page.rect.width,
                    height=page.rect.height,
                    extractor=extractor,
                    plain_chars=plain_chars,
                    structured_chars=structured_chars,
                    single_char_line_ratio=round(single, 4),
                    garbage_ratio=round(garbage, 5),
                    image_coverage=round(coverage, 3),
                    page_class=page_class,
                    gate_passed=gate_passed,
                    raw_text=raw_page_text,
                )
            )
            all_blocks.extend(blocks)
        for msg, pnos in sorted(mupdf_msgs.items()):
            pages_txt = ", ".join(map(str, sorted(set(pnos))[:10]))
            warnings.append(
                IngestWarning(
                    "extract",
                    "mupdf_warning",
                    f"{msg} (x{len(pnos)}; pages {pages_txt}{'…' if len(set(pnos)) > 10 else ''})",
                    severity="info",
                )
            )
        for i, b in enumerate(all_blocks):
            b.doc_ordinal = i
        image_only = sum(p.page_class == "image_only" for p in pages)
        pdf_class = (
            "digital"
            if image_only == 0
            else "scanned"
            if image_only >= 0.9 * len(pages)
            else "mixed"
        )
        stamp = ARXIV_STAMP.search(pages[0].raw_text) if pages else None
        if stamp and src.document_id and stamp.group("id") != src.document_id:
            warnings.append(
                IngestWarning(
                    "extract",
                    "identifier_mismatch",
                    f"PDF stamp says arXiv:{stamp.group('id')} but the path says {src.document_id}",
                    severity="error",
                )
            )
        return ExtractedDocument(
            source=src,
            page_count=doc.page_count,
            pdf_class=pdf_class,
            pages=pages,
            blocks=all_blocks,
            outline=doc.get_toc(simple=True),
            pdf_info={k: v for k, v in (doc.metadata or {}).items() if v},
            ingested_version=int(stamp.group("version")) if stamp else None,
            warnings=warnings,
        )
