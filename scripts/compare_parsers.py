"""Phase 1 sampled extraction experiment: compare PDF parsers on representative papers.

    python scripts/compare_parsers.py                      # all parsers, full sample
    python scripts/compare_parsers.py --parsers pypdf pymupdf --only 2305.18290

Requires the `profile` stage to have run (uses outline titles, caption counts,
margin patterns from data/profile/documents). Docling needs the `parser-eval`
extra. Outputs (git-ignored): data/profile/parser_eval/<parser>/<id>.{txt,md}
and data/profile/parser_eval/results.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pymupdf

from rag_papers.config import load_settings
from rag_papers.profiling import extraction_eval as ev

MAX_PAGES = 40

# Chosen from profile statistics (see docs/DATASET_PROFILE.md), one per risk factor.
SAMPLE: dict[str, str] = {
    "2305.18290": "typical single-column LaTeX conference paper with math and tables (NeurIPS)",
    "2201.11927": "most numbered display equations in the corpus (<=40 pages)",
    "2610.00327": "most table captions in the corpus (<=40 pages)",
    "2410.15236": "two-column layout on every page; bibliography not detected by profiler",
    "2412.04984": "glyph-by-glyph text on 56/72 pages (fragmented extraction)",
    "2503.04746": "Microsoft Word report, no arXiv stamp, non-LaTeX layout",
    "2209.10652": "HTML page printed from Chrome (Skia), contains an image-only page",
    "2610.01995": "highest garbage-glyph ratio in the corpus",
}


def _pages(path: Path) -> int:
    with pymupdf.open(path) as d:
        return min(d.page_count, MAX_PAGES)


def column_reference(path: Path, n: int) -> list[str]:
    """Paragraph openings on two-column pages in geometric order (left col, then right col)."""
    snippets: list[str] = []
    with pymupdf.open(path) as d:
        for i in range(n):
            page = d[i]
            w = page.rect.width
            blocks = [b for b in page.get_text("blocks") if b[6] == 0 and len(b[4]) > 120]
            narrow = [b for b in blocks if (b[2] - b[0]) < 0.48 * w]
            left = sorted((b for b in narrow if b[2] < w / 2 + 5), key=lambda b: b[1])
            right = sorted((b for b in narrow if b[0] > w / 2 - 5), key=lambda b: b[1])
            if len(left) < 2 or len(right) < 2:
                continue
            for b in left + right:
                words = ev.norm(b[4]).split()
                if len(words) >= 8:
                    snippets.append(" ".join(words[:8]))
    return snippets


def run_pypdf(path: Path, n: int) -> tuple[str, bool]:
    import pypdf

    r = pypdf.PdfReader(str(path))
    return "\n\n".join(r.pages[i].extract_text() or "" for i in range(n)), False


def run_pymupdf(path: Path, n: int) -> tuple[str, bool]:
    with pymupdf.open(path) as d:
        return "\n\n".join(d[i].get_text() for i in range(n)), False


def run_pymupdf_sorted(path: Path, n: int) -> tuple[str, bool]:
    with pymupdf.open(path) as d:
        return "\n\n".join(d[i].get_text(sort=True) for i in range(n)), False


def run_pymupdf4llm(path: Path, n: int) -> tuple[str, bool]:
    import pymupdf4llm

    chunks = pymupdf4llm.to_markdown(str(path), pages=list(range(n)), page_chunks=True)
    return "\n\n".join(c["text"] for c in chunks), True


_DOCLING = None


def run_docling(path: Path, n: int) -> tuple[str, bool]:
    global _DOCLING
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    if _DOCLING is None:
        opts = PdfPipelineOptions()
        opts.do_ocr = False  # corpus is born-digital (profile: 0 scanned docs)
        opts.do_table_structure = True
        _DOCLING = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
        )
    res = _DOCLING.convert(str(path), page_range=(1, n))
    return res.document.export_to_markdown(), True


PARSERS: dict[str, Callable[[Path, int], tuple[str, bool]]] = {
    "pypdf": run_pypdf,
    "pymupdf": run_pymupdf,
    "pymupdf_sorted": run_pymupdf_sorted,
    "pymupdf4llm": run_pymupdf4llm,
    "docling": run_docling,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parsers", nargs="*", default=list(PARSERS))
    ap.add_argument("--only", nargs="*", default=list(SAMPLE))
    args = ap.parse_args(argv)
    s = load_settings()
    out_dir = s.profile_dir / "parser_eval"
    results_path = out_dir / "results.json"
    results = json.loads(results_path.read_text("utf-8")) if results_path.is_file() else {}
    for doc_id in args.only:
        prof = json.loads((s.profile_dir / "documents" / f"{doc_id}.json").read_text("utf-8"))
        path = s.dataset_dir / doc_id / "paper.pdf"
        n = _pages(path)
        with pymupdf.open(path) as d:
            outline = [t for _, t, p in d.get_toc(simple=True) if 1 <= p <= n]
        col_ref = column_reference(path, n)
        for name in args.parsers:
            t0 = time.perf_counter()
            try:
                text, md = PARSERS[name](path, n)
                err = None
            except Exception as exc:  # noqa: BLE001 - record failures as results
                text, md, err = "", False, f"{type(exc).__name__}: {exc}"
            secs = time.perf_counter() - t0
            ext = "md" if md else "txt"
            (out_dir / name).mkdir(parents=True, exist_ok=True)
            (out_dir / name / f"{doc_id}.{ext}").write_text(text, "utf-8")
            metrics = ev.evaluate(
                text,
                markdown=md,
                outline_titles=outline,
                repeating_patterns=prof.get("repeating_margin_lines", []),
                column_snippets=col_ref,
            )
            results.setdefault(
                doc_id,
                {
                    "reason": SAMPLE.get(doc_id, ""),
                    "pages_evaluated": n,
                    "table_captions_in_range": None,
                },
            )
            results[doc_id]["pages_evaluated"] = n
            results[doc_id]["table_captions_profile_total"] = prof["table_captions"]
            results[doc_id]["figure_captions_profile_total"] = prof["figure_captions"]
            results[doc_id][name] = {
                "seconds": round(secs, 2),
                "sec_per_page": round(secs / n, 3),
                "error": err,
                **metrics,
            }
            print(
                f"{doc_id:12} {name:15} {secs:7.1f}s chars={metrics['chars']:>7} "
                f"hdr_txt={metrics['heading_text_recall']} "
                f"hdr_md={metrics['heading_markup_recall']} "
                f"tables={metrics['markdown_tables']} frag={metrics['single_char_line_ratio']} "
                f"col={metrics['column_order_ok']}/{metrics['column_snippet_recall']} "
                f"{'ERR ' + err if err else ''}",
                flush=True,
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            results_path.write_text(json.dumps(results, indent=2), "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
