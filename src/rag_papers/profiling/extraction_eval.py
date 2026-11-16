"""Parser-agnostic metrics for comparing PDF extraction outputs.

Ground truth comes from sources independent of the parser under test:
- the PDF outline (hyperref bookmarks) for heading text and order,
- the per-document profile (caption counts, repeating margin lines, bibliography years).
Everything else is an intrinsic property of the extracted text.
"""

from __future__ import annotations

import re
import unicodedata

from rag_papers.profiling.pdf_profile import YEAR

_NUM_PREFIX = re.compile(r"^(?:appendix\s+)?(?:[A-Z]|\d{1,2})(?:\.\d{1,2}){0,3}\.?\s+", re.I)
_MD_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$")
_MD_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_MD_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")  # GFM delimiter row
FORMULA_PLACEHOLDER = "<!-- formula-not-decoded -->"


def norm(text: str) -> str:
    """Comparison form: NFKC, lowercase, markdown/punctuation stripped, spaces collapsed."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[*_`#>|]", " ", text)
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def norm_heading(title: str) -> str:
    return norm(_NUM_PREFIX.sub("", unicodedata.normalize("NFKC", title).strip()))


def heading_metrics(outline_titles: list[str], output: str, markdown: bool) -> dict:
    """How many outline titles survive as text / as markdown headings, and in what order."""
    targets = [t for t in (norm_heading(x) for x in outline_titles) if len(t) >= 4]
    if not targets:
        return {
            "outline_titles": 0,
            "heading_text_recall": None,
            "heading_markup_recall": None,
            "heading_order_ok": None,
        }
    flat = norm(output)
    found_pos = []
    for t in targets:
        pos = flat.find(t)
        if pos >= 0:
            found_pos.append(pos)
    md_heads = (
        {norm_heading(m.group(1)) for line in output.splitlines() if (m := _MD_HEADING.match(line))}
        if markdown
        else set()
    )
    markup_hits = sum(1 for t in targets if any(t == h or t in h for h in md_heads))
    pairs = list(zip(found_pos, found_pos[1:], strict=False))
    return {
        "outline_titles": len(targets),
        "heading_text_recall": round(len(found_pos) / len(targets), 3),
        "heading_markup_recall": round(markup_hits / len(targets), 3) if markdown else None,
        "heading_order_ok": round(sum(a < b for a, b in pairs) / len(pairs), 3) if pairs else None,
    }


def markdown_table_count(output: str) -> int:
    """Count markdown table blocks (header row followed by a separator row)."""
    lines = output.splitlines()
    return sum(
        1
        for i in range(len(lines) - 1)
        if _MD_TABLE_ROW.match(lines[i])
        and _MD_TABLE_SEP.match(lines[i + 1])
        and (i == 0 or not _MD_TABLE_ROW.match(lines[i - 1]))
    )


def single_char_line_ratio(output: str) -> float:
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    return round(sum(len(ln) == 1 for ln in lines) / len(lines), 4) if lines else 0.0


def plausible_word_ratio(output: str) -> float:
    toks = re.findall(r"[A-Za-z]+", output)
    ok = sum(1 for t in toks if 2 <= len(t) <= 20 and re.search(r"[aeiouyAEIOUY]", t))
    return round(ok / len(toks), 4) if toks else 0.0


def margin_noise_lines(output: str, repeating_patterns: list[str]) -> int:
    """Lines of the output that match a header/footer pattern known to repeat across pages.

    Patterns come from the profile (digits replaced by '#'); bare page numbers are '#'.
    """
    pats = {p for p in repeating_patterns if p}
    count = 0
    for line in output.splitlines():
        key = re.sub(r"\d+", "#", re.sub(r"[*_`#]", "", line).strip().lower())
        if key and key in pats:
            count += 1
    return count


def references_year_mentions(output: str) -> int:
    """Year mentions after the last 'References'/'Bibliography' heading-like line."""
    lines = output.splitlines()
    idx = None
    for i, line in enumerate(lines):
        if re.match(
            r"^\s*(?:#+\s*)?(?:\**)?\s*(?:\d+\.?\s*)?(references|bibliography)\b\**\s*$", line, re.I
        ):
            idx = i
    if idx is None:
        return 0
    return sum(len(YEAR.findall(ln)) for ln in lines[idx + 1 :])


def column_order_score(reference_snippets: list[str], output: str) -> dict:
    """Fraction of consecutive reference paragraphs that appear in the same order in `output`.

    `reference_snippets` are paragraph openings in geometric reading order (left column
    top-to-bottom, then right column) built from block coordinates, independent of any
    parser's extraction order. Snippets not found in the output count as misses.
    """
    flat = norm(output)
    positions = [flat.find(norm(s)) for s in reference_snippets]
    found = [p for p in positions if p >= 0]
    pairs = list(zip(found, found[1:], strict=False))
    return {
        "column_snippets": len(reference_snippets),
        "column_snippet_recall": round(len(found) / len(reference_snippets), 3)
        if reference_snippets
        else None,
        "column_order_ok": round(sum(a < b for a, b in pairs) / len(pairs), 3) if pairs else None,
    }


def evaluate(
    output: str,
    *,
    markdown: bool,
    outline_titles: list[str],
    repeating_patterns: list[str],
    column_snippets: list[str] | None = None,
) -> dict:
    return {
        **column_order_score(column_snippets or [], output),
        "chars": len(re.sub(r"\s", "", output)),
        **heading_metrics(outline_titles, output, markdown),
        "markdown_tables": markdown_table_count(output) if markdown else None,
        "formula_placeholders": output.count(FORMULA_PLACEHOLDER),
        "single_char_line_ratio": single_char_line_ratio(output),
        "plausible_word_ratio": plausible_word_ratio(output),
        "margin_noise_lines": margin_noise_lines(output, repeating_patterns),
        "references_year_mentions": references_year_mentions(output),
        "replacement_chars": output.count("�"),
    }
