"""Document-level block classification (margins, stamp, captions, equations, code,
footnotes, duplicates). Only `paragraph` blocks are reclassified; nothing is deleted —
excluded types keep their raw text and are simply not chunked.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from rag_papers.ingest.models import ExtractedDocument
from rag_papers.profiling.pdf_profile import (
    ALGO_CAPTION,
    ARXIV_STAMP,
    EQ_NUMBER,
    EQ_NUMBER_ONLY,
    FIG_CAPTION,
    LISTING_CAPTION,
    TABLE_CAPTION,
)

MARGIN_ZONE = 0.08
PAGE_NUMBER_ZONE = 0.12
PAGE_NUMBER = re.compile(r"^(?:page\s*)?[ivxlc\d]{1,5}(?:\s*(?:of|/)\s*\d{1,5})?$", re.I)


def _margin_key(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", text.strip().lower()))


def body_font_size(doc: ExtractedDocument) -> float:
    sizes: Counter[float] = Counter()
    for b in doc.blocks:
        if b.font_size and b.block_type == "paragraph":
            sizes[round(b.font_size * 2) / 2] += len(b.raw_text)
    return sizes.most_common(1)[0][0] if sizes else 10.0


def classify_blocks(doc: ExtractedDocument) -> dict:
    """Mutates block types in place; returns counts for the document stats."""
    heights = {p.page_number: p.height for p in doc.pages}
    body = body_font_size(doc)
    n_pages = len(doc.pages)

    # Repeating header/footer text (digits normalised) in the top/bottom margin zones.
    seen_on: dict[str, set[int]] = defaultdict(set)
    for b in doc.blocks:
        if b.bbox is None or b.block_type != "paragraph":
            continue
        h = heights[b.page_number]
        if b.bbox[3] < MARGIN_ZONE * h or b.bbox[1] > (1 - MARGIN_ZONE) * h:
            seen_on[_margin_key(b.raw_text)].add(b.page_number)
    repeating = {k for k, pages in seen_on.items() if len(pages) >= max(3, 0.3 * n_pages)}

    counts: Counter[str] = Counter()
    prev = None
    for b in doc.blocks:
        if b.block_type != "paragraph":
            prev = b
            continue
        text = b.raw_text.strip()
        first = text.splitlines()[0].strip() if text else ""
        h = heights[b.page_number]
        in_margin = b.bbox is not None and (
            b.bbox[3] < MARGIN_ZONE * h or b.bbox[1] > (1 - MARGIN_ZONE) * h
        )
        # Bare page numbers sit slightly further from the edge than running headers
        # (corpus audit: 57 papers had them at 8-12 % of page height).
        near_margin = b.bbox is not None and (
            b.bbox[3] < PAGE_NUMBER_ZONE * h or b.bbox[1] > (1 - PAGE_NUMBER_ZONE) * h
        )
        new_type, reason = None, None
        if not text:
            new_type = "empty"
        elif b.rotated and ARXIV_STAMP.search(text):
            new_type = "arxiv_stamp"
        elif in_margin and _margin_key(text) in repeating:
            new_type, reason = "margin", "repeating_header_footer"
        elif near_margin and PAGE_NUMBER.match(text):
            new_type, reason = "margin", "page_number"
        elif (
            prev is not None
            and prev.page_number == b.page_number
            and len(text) > 20
            and prev.raw_text.strip() == text
        ):
            new_type, reason = "duplicate", "identical_to_previous_block"
        elif (
            FIG_CAPTION.match(first)
            or TABLE_CAPTION.match(first)
            or ALGO_CAPTION.match(first)
            or LISTING_CAPTION.match(first)
        ):
            new_type = "caption"
            b.metadata["caption_kind"] = (
                "figure"
                if FIG_CAPTION.match(first)
                else "table"
                if TABLE_CAPTION.match(first)
                else "algorithm"
                if ALGO_CAPTION.match(first)
                else "listing"
            )
        elif EQ_NUMBER_ONLY.match(text) or (
            len(text) <= 400
            and (b.math_ratio >= 0.3 or (b.math_ratio > 0.05 and EQ_NUMBER.search(text)))
        ):
            new_type = "equation"
        elif b.mono_ratio >= 0.7 and b.metadata.get("lines", 1) >= 2:
            new_type = "code"
        elif (
            b.font_size
            and b.font_size < body - 1.2
            and b.bbox is not None
            and b.bbox[1] > 0.75 * h
            and re.match(r"^[\d*†‡§]", text)
        ):
            new_type = "footnote"
        if new_type:
            b.block_type = new_type
            if reason:
                b.metadata["classified_as"] = reason
            counts[new_type] += 1
        prev = b
    return {
        "body_font_size": body,
        "repeating_margin_patterns": len(repeating),
        "classified": dict(counts),
    }
