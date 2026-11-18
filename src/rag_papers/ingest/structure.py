"""Section-aware structuring: headings → section tree → typed regions (DR-8).

Heading sources, in order of trust:
1. the PDF outline (hyperref bookmarks): entries are matched, in document order, to a block
   on their page (or the next). Fallback-extracted pages (no fonts) are first split at lines
   that equal an outline title so headings are not buried inside text blocks.
2. canonical unnumbered headings the outline usually omits (Abstract, References,
   Acknowledgments, Appendix, and template headings such as "NeurIPS Paper Checklist") —
   standalone blocks set in a distinctive style;
3. a style/numbering heuristic when there is no outline or < 50 % of it matches. Numbering
   schemes recognised: arabic (3, 3.1), roman (III.), letters (A., A.1). Style signals:
   larger font, bold, italic, all caps. Headings must be mostly alphabetic and not math.
Section types come from heading variants (Phase 1 canonical_section) and position.
"""

from __future__ import annotations

import difflib
import re

from rag_papers.ingest.models import Block, ExtractedDocument, IngestWarning, Section
from rag_papers.profiling.extraction_eval import norm_heading
from rag_papers.profiling.pdf_profile import canonical_section

ARABIC = re.compile(r"^(\d{1,2})((?:\.\d{1,2}){0,3})\.?\s+\S")
ROMAN = re.compile(r"^((?:X{0,2})(?:IX|IV|V?I{0,3}))\.\s+\S")
LETTER = re.compile(r"^(?:appendix\s+)?([A-Z])((?:\.\d{1,2}){0,3})(\.?)\s+\S", re.I)
NUMBER_ONLY = re.compile(r"^(?:[A-Z]|\d{1,2})(?:\.\d{1,2}){0,3}\.?$")
INLINE_ABSTRACT = re.compile(r"^\s*abstract\b[\s.:—–-]*(.*)$", re.I | re.S)
TEMPLATE_HEADING = re.compile(
    r"paper checklist|reproducibility checklist|"
    r"neurips .*checklist|^checklist$",
    re.I,
)
CANONICAL_STANDALONE = re.compile(
    r"^(?:abstract|references|bibliography|acknowledge?ments?|appendix|appendices|"
    r"supplementary materials?|author contributions)$",
    re.I,
)
CANDIDATE_TYPES = {"paragraph", "heading"}
MATHY = re.compile("[=<>^_\\\\∀-⋿←-⇿Α-ω′]")


def _alpha_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    return sum(c.isalpha() for c in chars) / len(chars) if chars else 0.0


def _all_caps(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 4 and sum(c.isupper() for c in letters) / len(letters) >= 0.8


def _numbering(text: str) -> tuple[str, int] | None:
    """('arabic'|'roman'|'letter', depth) for a numbered heading, else None."""
    t = text.strip()
    if m := ARABIC.match(t):
        return "arabic", 1 + m.group(2).count(".")
    if (m := ROMAN.match(t)) and m.group(1) and (_all_caps(t) or len(m.group(1)) > 1):
        return "roman", 1  # "I. Title" in mixed case is a letter (I = 9th item), not roman
    if m := LETTER.match(t):
        if m.group(2) or m.group(3) or t.lower().startswith("appendix"):
            return "letter", 1 + m.group(2).count(".")
        if len(t.split()) <= 10 and t.split()[1][:1].isupper():
            return "letter", 1
    return None


def _same_line(a: Block, b: Block) -> bool:
    return (
        a.bbox is not None
        and b.bbox is not None
        and a.page_number == b.page_number
        and abs(a.bbox[1] - b.bbox[1]) < 3
        and a.bbox[2] <= b.bbox[0] + 5
    )


def _mark_heading(doc: ExtractedDocument, i: int, level: int, source: str) -> None:
    b = doc.blocks[i]
    b.block_type = "heading"
    b.heading_level = level
    b.metadata["heading_source"] = source
    if i > 0:  # a bare section number set as its own block on the same line belongs to it
        p = doc.blocks[i - 1]
        if p.block_type == "paragraph" and NUMBER_ONLY.match(p.text or "") and _same_line(p, b):
            p.block_type = "heading"
            p.heading_level = level
            p.metadata["number_of_heading"] = True
            b.text = f"{p.text} {b.text}"


def _split_fallback_blocks(doc: ExtractedDocument) -> int:
    """Split unstructured (fallback) blocks at lines that equal an outline title."""
    titles: dict[int, set[str]] = {}
    for _, title, page in doc.outline:
        t = norm_heading(title)
        if len(t) >= 3:
            for p in (page, page + 1):
                titles.setdefault(p, set()).add(t)
    out: list[Block] = []
    splits = 0
    for b in doc.blocks:
        if b.bbox is not None or b.block_type != "paragraph" or b.page_number not in titles:
            out.append(b)
            continue
        cur: list[str] = []
        for line in b.text.split("\n") if "\n" in b.text else b.raw_text.splitlines():
            if norm_heading(line) in titles[b.page_number] and len(line) < 150:
                if cur:
                    out.append(_child(b, cur))
                    cur = []
                out.append(_child(b, [line]))
                splits += 1
            else:
                cur.append(line)
        if cur:
            out.append(_child(b, cur))
    if splits:
        doc.blocks = out
        for i, blk in enumerate(doc.blocks):
            blk.doc_ordinal = i
    return splits


def _child(parent: Block, lines: list[str]) -> Block:
    from rag_papers.ingest.normalize import normalize_chars

    raw = "\n".join(lines)
    return Block(
        page_number=parent.page_number,
        raw_text=raw,
        block_type="paragraph",
        extractor=parent.extractor,
        text=" ".join(normalize_chars(ln).strip() for ln in lines).strip(),
        metadata={**parent.metadata, "split_from_fallback_block": True},
    )


def _match_outline(doc: ExtractedDocument) -> tuple[int, int]:
    by_page: dict[int, list[int]] = {}
    for i, b in enumerate(doc.blocks):
        if b.block_type in CANDIDATE_TYPES and 0 < len(b.text) <= 250:
            by_page.setdefault(b.page_number, []).append(i)
    matched, usable, last = 0, 0, -1
    for level, title, page in doc.outline:
        target = norm_heading(title)
        if len(target) < 2:
            continue
        usable += 1
        best, best_score = None, 0.0
        for p in (page, page + 1):
            for i in by_page.get(p, []):
                if i <= last:
                    continue
                cand = norm_heading(doc.blocks[i].text)
                if not cand:
                    continue
                score = (
                    1.0
                    if cand == target
                    else (
                        0.95
                        if cand.startswith(target) and len(cand) - len(target) < 40
                        else difflib.SequenceMatcher(None, cand, target).ratio()
                    )
                )
                if score > best_score:
                    best, best_score = i, score
            if best_score >= 0.95:
                break
        if best is not None and best_score >= 0.85:
            _mark_heading(doc, best, level, "outline")
            matched += 1
            last = best
    return matched, usable


def _canonical_headings(doc: ExtractedDocument, body: float) -> int:
    found = 0
    for i, b in enumerate(doc.blocks):
        text = b.text.strip(" .:")
        is_template = len(text.split()) <= 6 and TEMPLATE_HEADING.search(text) is not None
        if b.block_type != "paragraph" or not (CANONICAL_STANDALONE.match(text) or is_template):
            continue
        styled = (
            b.is_bold
            or b.is_italic
            or _all_caps(b.text)
            or (b.font_size or 0) >= body + 0.9
            or b.bbox is None
        )
        if styled:
            _mark_heading(doc, i, 1, "canonical")
            found += 1
    return found


def _heuristic_headings(doc: ExtractedDocument, body: float) -> int:
    roman_seen = any(
        _numbering(b.text) == ("roman", 1) and _all_caps(b.text)
        for b in doc.blocks
        if b.block_type == "paragraph" and b.text
    )
    found, abstract_seen = 0, False
    for i, b in enumerate(doc.blocks):
        if b.block_type != "paragraph" or not b.text:
            continue
        text = b.text.strip()
        if re.match(r"^abstract[.:]?$", text, re.I) or (
            len(text) > 100 and INLINE_ABSTRACT.match(text)
        ):
            abstract_seen = True
            continue  # standalone: _canonical_headings; inline: build_structure
        if b.page_number == 1 and not abstract_seen and len(doc.pages) > 1:
            continue  # title / authors / affiliations are front matter
        words = text.split()
        if (
            not (1 <= len(words) <= 14)
            or len(text) > 120
            or b.math_ratio >= 0.3
            or _alpha_ratio(text) < 0.6
            or b.metadata.get("lines", 1) > 2
        ):
            continue
        numbering = _numbering(text)
        if numbering is None and text.endswith((".", ",", ";", ":")):
            continue
        bigger = (b.font_size or 0) >= body + 0.9
        much_bigger = (b.font_size or 0) >= body + 1.5
        styled = b.is_bold or b.is_italic or _all_caps(text) or bigger
        canonical = canonical_section(text) is not None
        level = None
        if numbering and styled:
            scheme, depth = numbering
            level = 2 if scheme == "letter" and roman_seen else depth
        elif canonical and styled and len(words) <= 6:
            level = 1
        elif (
            much_bigger
            and len(words) <= 10
            and not MATHY.search(text)
            and sum(sum(c.isalpha() for c in w) >= 3 for w in words) >= min(2, len(words))
        ):
            level = 1  # e.g. HTML-print headings; rejects large-font formulas
        if level:
            _mark_heading(doc, i, level, "font_heuristic")
            found += 1
    return found


def _section_type(
    heading: str, level: int, parent: Section | None, after_refs: bool, numbered_top_seen: bool
) -> str:
    if TEMPLATE_HEADING.search(heading):
        return "template"
    canon = canonical_section(heading)
    if canon in {"abstract", "references", "acknowledgments"}:
        return {
            "abstract": "abstract",
            "references": "references",
            "acknowledgments": "acknowledgments",
        }[canon]
    if parent is not None and parent.section_type in {"appendix", "references", "template"}:
        return parent.section_type
    if canon == "appendix" or after_refs:
        return "appendix"
    numbering = _numbering(heading)
    if level == 1 and numbering and numbering[0] == "letter" and numbered_top_seen:
        return "appendix"  # lettered top-level sections after numbered ones
    return "body"


def build_structure(doc: ExtractedDocument, body_font: float) -> dict:
    splits = _split_fallback_blocks(doc) if doc.outline else 0
    matched, usable = _match_outline(doc) if doc.outline else (0, 0)
    source = "outline"
    if not doc.outline or matched < 0.5 * max(1, usable):
        if doc.outline:
            doc.warnings.append(
                IngestWarning(
                    "structure",
                    "outline_unmatched",
                    f"only {matched}/{usable} outline entries matched blocks; using heuristic",
                )
            )
            for b in doc.blocks:
                if b.metadata.get("heading_source") == "outline":
                    b.block_type, b.heading_level = "paragraph", None
                    b.metadata.pop("heading_source", None)
        _heuristic_headings(doc, body_font)
        source = "font_heuristic"
    canonical = _canonical_headings(doc, body_font)

    sections: list[Section] = [
        Section(0, "Front matter", 0, "front_matter", "synthetic", None, 1, 1, "Front matter")
    ]
    stack, current = [0], 0
    after_refs = numbered_top_seen = False
    for b in doc.blocks:
        if b.block_type == "heading" and b.metadata.get("number_of_heading"):
            b.section_index = None  # resolved to the title's section below
            continue
        if b.block_type == "heading":
            level = b.heading_level or 1
            while len(stack) > 1 and sections[stack[-1]].level >= level:
                stack.pop()
            parent = sections[stack[-1]] if stack[-1] != 0 else None
            stype = _section_type(b.text, level, parent, after_refs, numbered_top_seen)
            numbering = _numbering(b.text)
            if level == 1 and numbering and numbering[0] in {"arabic", "roman"}:
                numbered_top_seen = True
            if stype == "references":
                after_refs = True
            sec = Section(
                len(sections),
                b.text,
                level,
                stype,
                b.metadata.get("heading_source", source),
                parent.index if parent else None,
                b.page_number,
                b.page_number,
            )
            sec.path = (f"{parent.path} > {sec.heading}" if parent else sec.heading)[:500]
            sections.append(sec)
            stack.append(sec.index)
            current = sec.index
        elif (
            b.block_type == "paragraph"
            and current == 0
            and b.page_number <= 2
            and len(b.text) > 100
            and INLINE_ABSTRACT.match(b.text)
        ):
            sec = Section(
                len(sections),
                "Abstract",
                1,
                "abstract",
                "synthetic",
                None,
                b.page_number,
                b.page_number,
                "Abstract",
            )
            sections.append(sec)
            stack, current = [0, sec.index], sec.index
        b.section_index = current
        s = sections[current]
        s.page_end = max(s.page_end, b.page_number)
    for i, b in enumerate(doc.blocks):
        if b.section_index is None:
            b.section_index = doc.blocks[i + 1].section_index if i + 1 < len(doc.blocks) else 0
    for b in doc.blocks:
        if b.block_type == "paragraph" and sections[b.section_index].section_type == "references":
            b.block_type = "reference"
    doc.sections = sections
    if len(sections) == 1:
        doc.warnings.append(
            IngestWarning(
                "structure",
                "no_sections_detected",
                "no headings found; whole document is one section",
            )
        )
    if not any(s.section_type == "references" for s in sections):
        doc.warnings.append(
            IngestWarning(
                "structure",
                "no_references_section",
                "no bibliography heading detected",
                severity="info",
            )
        )
    return {
        "heading_source": source,
        "outline_entries": len(doc.outline),
        "outline_usable": usable,
        "outline_matched": matched,
        "fallback_splits": splits,
        "canonical_headings": canonical,
        "sections": len(sections),
        "section_types": {
            t: sum(s.section_type == t for s in sections)
            for t in sorted({s.section_type for s in sections})
        },
    }
