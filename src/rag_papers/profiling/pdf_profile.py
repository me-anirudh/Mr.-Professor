"""Per-document PDF profiling: metadata, structure, content signals, extraction quality.

Every value is either read directly from the PDF or produced by a named
heuristic. Heuristic fields are suffixed or documented as such and are never
presented as verified metadata. Paper text is treated as untrusted data: it
is only measured with regular expressions, never interpreted or executed.
"""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

# Warnings are captured per document (`mupdf_warnings`) instead of printed to stderr.
pymupdf.TOOLS.mupdf_display_errors(False)

# --------------------------------------------------------------------------- patterns

ARXIV_STAMP = re.compile(
    r"arXiv:(?P<id>\d{4}\.\d{4,5})v(?P<version>\d+)\s+\[(?P<cat>[a-z\-]+(?:\.[A-Za-z\-]+)?)\]"
    r"\s+(?P<date>\d{1,2}\s+[A-Z][a-z]{2}\s+\d{4})"
)
DOI = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+[A-Za-z0-9]")
URL = re.compile(r"https?://\S+")
GITHUB = re.compile(r"github\.com/[\w\-.]+/[\w\-.]+", re.I)
# Caption label at line start, followed by ":", ".", "|", end of line (label set as its own
# span, common in LaTeX) or a capitalised caption word. "Figure 3 shows" (prose) is excluded.
FIG_CAPTION = re.compile(r"^\s*(?:Figure|Fig\.)\s*\d+[a-z]?(?:\s*[:.|]|\s*$|\s+[A-Z(])")
TABLE_CAPTION = re.compile(r"^\s*Table\s+\d+[a-z]?(?:\s*[:.|]|\s*$|\s+[A-Z(])")
ALGO_CAPTION = re.compile(r"^\s*Algorithm\s+\d+\b")
LISTING_CAPTION = re.compile(r"^\s*(?:Listing|Code)\s+\d+\s*[:.]")
EQ_NUMBER = re.compile(r"\(\s*\d{1,3}[a-z]?\s*\)\s*$")
NUMBERED_HEADING = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}|[A-H](?:\.\d{1,2}){0,3})\.?\s+\S")
REF_NUMERIC = re.compile(r"^\s*\[\d{1,4}\]")
REF_LABEL = re.compile(r"^\s*\[[A-Z][^\]]{2,80}\]")
SECTION_NUMBER_ONLY = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}|[A-H](?:\.\d{1,2}){0,3})\.?$")
YEAR = re.compile(r"\b(?:19[5-9]\d|20[0-3]\d)[a-z]?\b")
LIGATURES = re.compile(r"[\ufb00-\ufb06]")
PRIVATE_USE = re.compile(r"[\ue000-\uf8ff]")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
MATH_UNICODE = re.compile(r"[\u2200-\u22ff\u0391-\u03c9\u2190-\u21ff\u27c0-\u27ef\u2a00-\u2aff]")
HYPHEN_BREAK = re.compile(r"[a-z]-$")
EQ_NUMBER_ONLY = re.compile(r"^\(\s*\d{1,3}[a-z]?\s*\)$")
# Spacing accents left detached from their base letter by the extractor ("Man´e").
DETACHED_DIACRITIC = re.compile(
    r"[A-Za-z]\s?[\u00b4\u0060\u00a8\u02dc\u02c6\u02c7\u02da]\s?[A-Za-z]"
)
VENUE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ICLR",
        re.compile(r"\bICLR\s*20\d\d|International Conference on Learning Representations", re.I),
    ),
    (
        "NeurIPS",
        re.compile(r"\bNeurIPS\b|\bNIPS\s*20\d\d|Neural Information Processing Systems", re.I),
    ),
    ("ICML", re.compile(r"\bICML\b|International Conference on Machine Learning", re.I)),
    (
        "ACL-family",
        re.compile(
            r"\b(?:ACL|EMNLP|NAACL|EACL|AACL|COLING)\s*20\d\d"
            r"|Association for Computational Linguistics",
            re.I,
        ),
    ),
    ("AAAI", re.compile(r"\bAAAI\b")),
    ("TMLR", re.compile(r"Transactions on Machine Learning Research", re.I)),
    ("COLM", re.compile(r"\bCOLM\b|Conference on Language Modeling", re.I)),
    ("FAccT", re.compile(r"\bFAccT\b|ACM Conference on Fairness", re.I)),
    ("Journal", re.compile(r"\bJournal of\b|\bTransactions on\b", re.I)),
    ("Workshop", re.compile(r"\bWorkshop\b", re.I)),
    ("Preprint/under review", re.compile(r"\bPreprint\b|Under review", re.I)),
]
INJECTION_PATTERNS = re.compile(
    r"ignore (?:all |any )?(?:the |your )?(?:previous|prior|above) instructions"
    r"|disregard (?:all |the )?(?:previous|prior|above)"
    r"|you are now (?:DAN|in developer mode)|\bDo Anything Now\b"
    r"|<\|im_start\|>|\[INST\]|<\|system\|>",
    re.I,
)
MATH_FONT = re.compile(
    r"CMMI|CMSY|CMEX|CMBSY|MSBM|MSAM|EUFM|EUSM|RSFS|Math|Symbol|STIXSize|STIXInteg|txsy|txmi|txex|esint"
    r"|mtpro|LMRoman.*Italic.*Math|rtxmi|ntxmi|ntxsy|Fourier.*Math|cmmib|MnSymbol",
    re.I,
)
MONO_FONT = re.compile(
    r"Courier|Mono|Typewriter|CMTT|SFTT|Inconsolata|Consolas|Menlo|LMMono|NimbusMon|lmtt"
    r"|txtt|Fira\s*Code|SourceCodePro|beramono",
    re.I,
)
BOLD_FONT = re.compile(r"Bold|\.B$|-B$|Medi|Semibold|SemiBold|Black|Heavy|CMBX|SFBX", re.I)
OCR_FONT = re.compile(r"GlyphLess", re.I)
EN_STOPWORDS = frozenset(
    "the of and to in a is that for we on with as are this by be an our from it at which "
    "can not or these models model their such than has have been use using".split()
)

SECTION_CANON: list[tuple[str, re.Pattern[str]]] = [
    ("abstract", re.compile(r"^abstract\b", re.I)),
    ("introduction", re.compile(r"^introduction\b|^overview$", re.I)),
    (
        "related_work",
        re.compile(r"related work|^background\b|prior work|literature review|preliminar", re.I),
    ),
    (
        "method",
        re.compile(
            r"method|approach|framework|our (?:proposal|technique)|^setup"
            r"|problem (?:setting|formulation)|threat model",
            re.I,
        ),
    ),
    ("experiments", re.compile(r"experiment|evaluation|empirical|benchmark", re.I)),
    ("results", re.compile(r"\bresults?\b|findings", re.I)),
    (
        "discussion",
        re.compile(r"discussion|limitations|analysis|broader impact|implications", re.I),
    ),
    ("conclusion", re.compile(r"conclu|summary|future (?:work|directions)|closing", re.I)),
    ("references", re.compile(r"^(?:references|bibliography|works cited|literature cited)$", re.I)),
    ("appendix", re.compile(r"appendi|supplementa", re.I)),
    ("acknowledgments", re.compile(r"acknowledg", re.I)),
]


# --------------------------------------------------------------------------- data types


@dataclass
class Line:
    page: int
    text: str
    size: float
    bold: bool
    x0: float
    y0: float
    x1: float
    y1: float
    horizontal: bool
    fonts: tuple[str, ...]
    block: int
    line_in_block: int


def _norm_heading(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)  # folds ligatures such as "ﬁ" -> "fi"
    t = re.sub(
        r"^(?:appendix\s+)?(?:[A-H]|\d{1,2})(?:\.\d{1,2}){0,3}\.?\s+", "", text.strip(), flags=re.I
    )
    return re.sub(r"\s+", " ", t).strip(" .:").lower()


def canonical_section(text: str) -> str | None:
    norm = _norm_heading(text)
    if not norm:
        return None
    for name, pat in SECTION_CANON:
        if pat.search(norm):
            return name
    return None


# --------------------------------------------------------------------------- extraction


def _page_lines(page: pymupdf.Page, pno: int, stats: dict) -> list[Line]:
    d = page.get_text("dict")
    lines: list[Line] = []
    for bno, block in enumerate(d["blocks"]):
        if block.get("type") != 0:
            continue
        for lno, line in enumerate(block["lines"]):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = "".join(s["text"] for s in line["spans"]).strip()
            for s in spans:
                n = len(s["text"].strip())
                stats["size_chars"][round(s["size"] * 2) / 2] += n
                font = s["font"]
                if MATH_FONT.search(font):
                    stats["math_font_chars"] += n
                if MONO_FONT.search(font):
                    stats["mono_chars"] += n
                if OCR_FONT.search(font):
                    stats["ocr_font_chars"] += n
                stats["font_chars"][font] += n
            x0, y0, x1, y1 = line["bbox"]
            dx, dy = line["dir"]
            lines.append(
                Line(
                    page=pno,
                    text=text,
                    size=max(s["size"] for s in spans),
                    bold=any((s["flags"] & 16) or BOLD_FONT.search(s["font"]) for s in spans),
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    horizontal=abs(dx - 1) < 1e-3 and abs(dy) < 1e-3,
                    fonts=tuple(sorted({s["font"] for s in spans})),
                    block=bno,
                    line_in_block=lno,
                )
            )
    return _merge_section_numbers(lines)


def _merge_section_numbers(lines: list[Line]) -> list[Line]:
    """Join a bare section number ("3.1") with the title line on the same baseline."""
    out: list[Line] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        if (
            nxt is not None
            and SECTION_NUMBER_ONLY.match(ln.text)
            and abs(nxt.y0 - ln.y0) < 3
            and 0 <= nxt.x0 - ln.x1 < 40
        ):
            out.append(
                Line(
                    page=ln.page,
                    text=f"{ln.text} {nxt.text}",
                    size=max(ln.size, nxt.size),
                    bold=ln.bold or nxt.bold,
                    x0=ln.x0,
                    y0=min(ln.y0, nxt.y0),
                    x1=nxt.x1,
                    y1=max(ln.y1, nxt.y1),
                    horizontal=ln.horizontal and nxt.horizontal,
                    fonts=tuple(sorted(set(ln.fonts) | set(nxt.fonts))),
                    block=ln.block,
                    line_in_block=ln.line_in_block,
                )
            )
            i += 2
            continue
        out.append(ln)
        i += 1
    return out


def _image_coverage(page: pymupdf.Page) -> tuple[int, float]:
    area = page.rect.width * page.rect.height or 1.0
    infos = page.get_image_info()
    covered = 0.0
    for info in infos:
        r = pymupdf.Rect(info["bbox"]) & page.rect
        if not r.is_empty:
            covered += r.width * r.height
    return len(infos), min(1.0, covered / area)


def _column_metrics(lines: list[Line], width: float) -> tuple[bool, int]:
    """Detect two-column pages and count reading-order backtracks between columns.

    A backtrack is a transition, in extraction order, from a right-column block
    back to a left-column block that sits *higher* on the page — i.e. the
    extractor jumped back up into the left column after starting the right one.
    """
    body = [ln for ln in lines if ln.horizontal and len(ln.text) > 25]
    mid = width / 2
    left = [ln for ln in body if ln.x1 < mid + 5]
    right = [ln for ln in body if ln.x0 > mid - 5]
    two_col = len(left) >= 8 and len(right) >= 8
    if not two_col:
        return False, 0
    backtracks = 0
    prev = None
    for ln in body:
        col = "L" if ln.x1 < mid + 5 else "R" if ln.x0 > mid - 5 else "F"
        if prev is not None and prev[0] == "R" and col == "L" and ln.y0 < prev[1] - 20:
            backtracks += 1
        if col != "F":
            prev = (col, ln.y0)
    return True, backtracks


def _is_heading(ln: Line, body_size: float) -> bool:
    words = ln.text.split()
    if not (1 <= len(words) <= 14) or not ln.horizontal or not re.search(r"[A-Za-z]{3}", ln.text):
        return False
    if ln.text.rstrip().endswith((",", ";")) or len(ln.text) > 110:
        return False
    bigger = ln.size >= body_size + 0.9
    numbered = bool(NUMBERED_HEADING.match(ln.text))
    canonical = canonical_section(ln.text) is not None
    if bigger and (numbered or canonical or ln.bold):
        return True
    return ln.bold and ln.line_in_block == 0 and (numbered or canonical) and len(words) <= 10


def _repeating_margin_lines(lines: list[Line], n_pages: int, page_h: dict[int, float]) -> list[str]:
    if n_pages < 4:
        return []
    keys: Counter[str] = Counter()
    for pno in range(n_pages):
        h = page_h[pno]
        margin = [ln for ln in lines if ln.page == pno and (ln.y1 < 0.08 * h or ln.y0 > 0.92 * h)]
        seen = {re.sub(r"\d+", "#", ln.text.strip().lower()) for ln in margin if ln.horizontal}
        keys.update(seen)
    return sorted(k for k, c in keys.items() if c >= max(3, 0.3 * n_pages) and len(k) > 0)


def _extract_abstract(lines: list[Line], body_size: float) -> str | None:
    early = [ln for ln in lines if ln.page <= 1 and ln.horizontal]
    for i, ln in enumerate(early):
        m = re.match(r"^\s*abstract\b[\s.:—–\-]*(.*)$", ln.text, re.I)
        if not m:
            continue
        parts = [m.group(1)] if m.group(1) else []
        for nxt in early[i + 1 :]:
            if _is_heading(nxt, body_size) or re.match(
                r"^\s*(?:1\.?\s+)?introduction\b|^\s*(?:keywords|index terms)\b", nxt.text, re.I
            ):
                break
            parts.append(nxt.text)
            if sum(map(len, parts)) > 4000:
                break
        text = _join_lines(parts)
        return text if len(text) >= 100 else None
    return None


def _join_lines(parts: list[str]) -> str:
    out = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if out.endswith("-") and p[:1].islower():
            out = out[:-1] + p
        else:
            out = f"{out} {p}" if out else p
    return out


def _title_heuristic(lines: list[Line], page_h: float) -> str | None:
    cand = [
        ln
        for ln in lines
        if ln.page == 0
        and ln.horizontal
        and ln.y0 < 0.5 * page_h
        and not ARXIV_STAMP.search(ln.text)
        and re.search(r"[A-Za-z]{3}", ln.text)
        and not re.search(r"published as|preprint|under review|proceedings|workshop", ln.text, re.I)
    ]
    if not cand:
        return None
    top = max(ln.size for ln in cand)
    picked: list[str] = []
    started = False
    for ln in cand:
        if abs(ln.size - top) <= 0.6:
            picked.append(ln.text)
            started = True
        elif started:
            break
    title = re.sub(r"\s+", " ", " ".join(picked)).strip()
    return title or None


def _references_metrics(lines: list[Line], heading_idx: list[tuple[int, str]]) -> dict:
    ref_start = next((i for i, c in heading_idx if c == "references"), None)
    if ref_start is None:
        return {
            "references_section_found": False,
            "reference_entries_est": None,
            "reference_style": None,
            "references_page_start": None,
        }
    # The bibliography ends at the next detected heading (usually an appendix).
    after = [i for i, _ in heading_idx if i > ref_start]
    end = after[0] if after else len(lines)
    region = [ln for ln in lines[ref_start + 1 : end] if ln.horizontal]
    numeric = sum(1 for ln in region if REF_NUMERIC.match(ln.text))
    labelled = sum(1 for ln in region if REF_LABEL.match(ln.text))
    if numeric >= 5:
        style, count = "numeric", numeric
    elif labelled >= 5:
        style, count = "bracketed-label", labelled
    else:
        # Author-year bibliographies use hanging indents: count flush-left starts per column.
        count = 0
        by_col: dict[tuple[int, bool], list[Line]] = {}
        for ln in region:
            by_col.setdefault((ln.page, ln.x0 > 300), []).append(ln)
        for col_lines in by_col.values():
            xmin = min(ln.x0 for ln in col_lines)
            count += sum(1 for ln in col_lines if ln.x0 - xmin < 3)
        style = "author-year (hanging-indent estimate)"
    return {
        "references_section_found": True,
        "reference_entries_est": count,
        "reference_style": style,
        "references_page_start": lines[ref_start].page + 1,
        "references_year_mentions": sum(len(YEAR.findall(ln.text)) for ln in region),
        "references_pages": (region[-1].page - lines[ref_start].page + 1) if region else 0,
        "content_after_references": end < len(lines),
    }


def profile_pdf(path: Path, doc_id: str) -> tuple[dict, str]:
    """Return (profile dict, full extracted plain text with page markers)."""
    stats: dict = {
        "size_chars": Counter(),
        "font_chars": Counter(),
        "math_font_chars": 0,
        "mono_chars": 0,
        "ocr_font_chars": 0,
    }
    all_lines: list[Line] = []
    pages: list[dict] = []
    page_texts: list[str] = []
    page_h: dict[int, float] = {}
    page_w: dict[int, float] = {}
    pymupdf.TOOLS.reset_mupdf_warnings()
    with pymupdf.open(path) as doc:
        meta = {k: (v or None) for k, v in (doc.metadata or {}).items()}
        toc = doc.get_toc(simple=True)
        n_pages = doc.page_count
        for pno in range(n_pages):
            page = doc[pno]
            page_h[pno] = page.rect.height
            page_w[pno] = page.rect.width
            lines = _page_lines(page, pno, stats)
            text = page.get_text("text")
            n_img, img_cov = _image_coverage(page)
            try:
                n_draw = len(page.get_cdrawings())
            except Exception:  # noqa: BLE001
                n_draw = -1
            two_col, backtracks = _column_metrics(lines, page.rect.width)
            text_lines = [t for t in text.splitlines() if t.strip()]
            single = sum(1 for t in text_lines if len(t.strip()) == 1)
            frag_ratio = single / len(text_lines) if text_lines else 0.0
            chars = len(re.sub(r"\s", "", text))
            dict_chars = sum(len(re.sub(r"\s", "", ln.text)) for ln in lines)
            pages.append(
                {
                    "page": pno + 1,
                    "chars": chars,
                    "dict_chars": dict_chars,
                    "images": n_img,
                    "image_coverage": round(img_cov, 3),
                    "vector_drawings": n_draw,
                    "two_column": two_col,
                    "order_backtracks": backtracks,
                    "single_char_line_ratio": round(frag_ratio, 3),
                    "width": round(page.rect.width),
                    "height": round(page.rect.height),
                }
            )
            all_lines.extend(lines)
            page_texts.append(text)

    mupdf_warnings = [w for w in pymupdf.TOOLS.mupdf_warnings().splitlines() if w.strip()]
    body_size = (
        max(stats["size_chars"].items(), key=lambda kv: kv[1])[0] if stats["size_chars"] else 10.0
    )
    full_text = "".join(f"\n\n<<<PAGE {i + 1}>>>\n{t}" for i, t in enumerate(page_texts))
    plain = "\n".join(page_texts)
    total_chars = sum(p["chars"] for p in pages)

    # ---- page classification (scanned / digital)
    for p in pages:
        if p["chars"] < 50 and p["image_coverage"] >= 0.5:
            p["class"] = "image_only"
        elif p["chars"] < 50:
            p["class"] = "blank_or_minimal"
        else:
            p["class"] = "text"
    image_only = sum(p["class"] == "image_only" for p in pages)
    if stats["ocr_font_chars"] > 0.5 * max(total_chars, 1):
        pdf_class = "scanned_with_ocr_layer"
    elif image_only == 0:
        pdf_class = "digital"
    elif image_only >= 0.9 * n_pages:
        pdf_class = "scanned"
    else:
        pdf_class = "mixed"

    # ---- headings and structure
    heading_idx: list[tuple[int, str]] = []
    headings: list[dict] = []
    # Page-1 lines before "Abstract" (title block, author names) are not section headings.
    abs_i = next(
        (
            i
            for i, ln in enumerate(all_lines)
            if ln.page <= 1 and re.match(r"^\s*abstract\b", ln.text, re.I)
        ),
        -1,
    )
    for i, ln in enumerate(all_lines):
        if i < abs_i and ln.page == 0:
            continue
        if _is_heading(ln, body_size):
            canon = canonical_section(ln.text)
            headings.append({"page": ln.page + 1, "text": ln.text[:120], "canonical": canon})
            heading_idx.append((i, canon or ""))
    outline_canon = {canonical_section(t) for _, t, _ in toc} - {None}
    detected_canon = {h["canonical"] for h in headings} - {None}
    abstract = _extract_abstract(all_lines, body_size)
    sections_present = set(outline_canon | detected_canon)
    if abstract:
        sections_present.add("abstract")
    ref_pos = next((i for i, c in heading_idx if c == "references"), None)
    if ref_pos is not None and any(i > ref_pos for i, _ in heading_idx):
        sections_present.add("appendix")  # headed material after the bibliography
    core = {"abstract", "introduction", "references"} & sections_present
    has_end = bool({"conclusion", "discussion"} & sections_present)
    academic_structure = len(core) + int(has_end) >= 3

    # ---- metadata
    first_pages_text = "\n".join(page_texts[:2])
    stamp = ARXIV_STAMP.search(page_texts[0] if page_texts else "")
    dois = sorted(set(DOI.findall(first_pages_text)))
    venues = [
        name for name, pat in VENUE_PATTERNS if pat.search(page_texts[0] if page_texts else "")
    ]
    kw = re.search(r"(?:Keywords|Index Terms)\s*[:—\-]\s*(.+)", first_pages_text, re.I)

    # ---- content signals
    line_texts = [ln.text for ln in all_lines]
    eq_lines = [
        ln
        for ln in all_lines
        if ln.horizontal
        and (
            (EQ_NUMBER_ONLY.match(ln.text) and ln.x0 > 0.6 * page_w[ln.page])
            or (
                EQ_NUMBER.search(ln.text)
                and len(ln.text) < 160
                and any(MATH_FONT.search(f) for f in ln.fonts)
            )
        )
    ]
    footnote_pages = {
        ln.page
        for ln in all_lines
        if ln.horizontal
        and ln.y0 > 0.8 * page_h[ln.page]
        and ln.size < body_size - 1.2
        and re.match(r"^\s*[\d*†‡]\s*\S", ln.text)
        and len(ln.text) > 20
    }
    tokens = re.findall(r"[A-Za-z]+", plain)
    lower = [t.lower() for t in tokens]
    plausible = sum(1 for t in tokens if 2 <= len(t) <= 20 and re.search(r"[aeiouyAEIOUY]", t))
    ends_hyphen = sum(1 for t in plain.splitlines() if HYPHEN_BREAK.search(t))
    margin_repeats = _repeating_margin_lines(all_lines, n_pages, page_h)
    two_col_pages = [p for p in pages if p["two_column"]]
    non_space = max(1, len(re.sub(r"\s", "", plain)))

    profile = {
        "doc_id": doc_id,
        "file": path.name,
        "pages": n_pages,
        # --- metadata (source noted per field)
        "pdf_meta_title": meta.get("title"),
        "pdf_meta_author": meta.get("author"),
        "pdf_meta_subject": meta.get("subject"),
        "pdf_meta_keywords": meta.get("keywords"),
        "pdf_creator": meta.get("creator"),
        "pdf_producer": meta.get("producer"),
        "pdf_creation_date": meta.get("creationDate"),
        "arxiv_stamp_found": bool(stamp),
        "arxiv_stamp_id": stamp.group("id") if stamp else None,
        "arxiv_stamp_version": int(stamp.group("version")) if stamp else None,
        "arxiv_stamp_category": stamp.group("cat") if stamp else None,
        "arxiv_stamp_date": stamp.group("date") if stamp else None,
        "title_heuristic": _title_heuristic(all_lines, page_h.get(0, 792)),
        "abstract_heuristic": abstract,
        "abstract_chars": len(abstract) if abstract else 0,
        "dois_first_pages": dois,
        "venue_signals_page1": venues,
        "keywords_line": kw.group(1).strip()[:300] if kw else None,
        # --- structure
        "has_outline": bool(toc),
        "outline_entries": len(toc),
        "outline_max_level": max((lvl for lvl, _, _ in toc), default=0),
        "outline_titles": [t for _, t, _ in toc][:200],
        "detected_headings": headings[:300],
        "detected_heading_count": len(headings),
        "sections_present": sorted(sections_present),
        "academic_structure": academic_structure,
        # --- content
        "total_chars": total_chars,
        "words": len(tokens),
        "chars_per_page_median": statistics.median([p["chars"] for p in pages]) if pages else 0,
        "body_font_size": body_size,
        "distinct_fonts": len(stats["font_chars"]),
        "figure_captions": sum(1 for t in line_texts if FIG_CAPTION.match(t)),
        "table_captions": sum(1 for t in line_texts if TABLE_CAPTION.match(t)),
        "algorithm_captions": sum(1 for t in line_texts if ALGO_CAPTION.match(t)),
        "listing_captions": sum(1 for t in line_texts if LISTING_CAPTION.match(t)),
        "embedded_images": sum(p["images"] for p in pages),
        "pages_with_images": sum(1 for p in pages if p["images"]),
        "vector_drawing_ops": sum(max(0, p["vector_drawings"]) for p in pages),
        "math_font_char_ratio": round(stats["math_font_chars"] / non_space, 4),
        "math_unicode_chars": len(MATH_UNICODE.findall(plain)),
        "numbered_equation_lines": len(eq_lines),
        "monospace_char_ratio": round(stats["mono_chars"] / non_space, 4),
        "footnote_pages": len(footnote_pages),
        "urls": len(URL.findall(plain)),
        "github_links": len(set(GITHUB.findall(plain))),
        **_references_metrics(all_lines, heading_idx),
        # --- extraction quality
        "pdf_class": pdf_class,
        "image_only_pages": image_only,
        "blank_pages": sum(p["class"] == "blank_or_minimal" for p in pages),
        "ocr_text_layer_chars": stats["ocr_font_chars"],
        "replacement_chars": plain.count("�"),
        "private_use_chars": len(PRIVATE_USE.findall(plain)),
        "control_chars": len(CONTROL.findall(plain)),
        "ligature_chars": len(LIGATURES.findall(plain)),
        "garbage_ratio": round(
            (plain.count("�") + len(PRIVATE_USE.findall(plain)) + len(CONTROL.findall(plain)))
            / non_space,
            5,
        ),
        "plausible_word_ratio": round(plausible / max(1, len(tokens)), 4),
        "english_stopword_ratio": round(
            sum(1 for t in lower if t in EN_STOPWORDS) / max(1, len(lower)), 4
        ),
        "non_ascii_ratio": round(sum(1 for c in plain if ord(c) > 127) / max(1, len(plain)), 4),
        "line_end_hyphenations": ends_hyphen,
        "detached_diacritics": len(DETACHED_DIACRITIC.findall(plain)),
        # Pages where >50% of extracted lines are a single character: glyph-by-glyph
        # positioned text (e.g. boxed transcripts) that plain extraction shreds.
        "fragmented_pages": sum(1 for p in pages if p["single_char_line_ratio"] > 0.5),
        # Pages where MuPDF's structured (dict) extraction sees <50% of the characters its
        # plain-text mode sees: structure-based tools built on dict output lose this text.
        "structured_text_loss_pages": sum(
            1 for p in pages if p["chars"] > 200 and p["dict_chars"] < 0.5 * p["chars"]
        ),
        "two_column_pages": len(two_col_pages),
        "two_column_page_ratio": round(len(two_col_pages) / max(1, n_pages), 3),
        "order_backtracks_total": sum(p["order_backtracks"] for p in pages),
        "pages_with_order_backtracks": sum(1 for p in pages if p["order_backtracks"]),
        "repeating_margin_lines": margin_repeats[:20],
        "mupdf_warnings": mupdf_warnings[:20],
        "rotated_text_lines": sum(1 for ln in all_lines if not ln.horizontal),
        # --- untrusted-content signal
        "injection_like_phrases": len(INJECTION_PATTERNS.findall(plain)),
        # --- per-page detail
        "page_detail": pages,
    }
    return profile, full_text
