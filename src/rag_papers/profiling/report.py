"""Build committed dataset reports from `data/profile/` outputs.

Every statistic in the generated files is computed here from stage outputs; nothing is
typed in by hand. Outputs contain metadata and measurements only (abstracts are cut to a
short snippet), never full paper text. Output is deterministic: no timestamps, sorted keys.
"""

from __future__ import annotations

import csv
import io
import json
import statistics
from collections import Counter
from pathlib import Path

ABSTRACT_SNIPPET = 200


def _load(profile_dir: Path) -> dict:
    docs = {}
    for f in sorted((profile_dir / "documents").glob("*.json")):
        d = json.loads(f.read_text("utf-8"))
        docs[d["doc_id"]] = d

    def opt(name: str, default):
        p = profile_dir / name
        return json.loads(p.read_text("utf-8")) if p.is_file() else default

    return {
        "inventory": json.loads((profile_dir / "inventory.json").read_text("utf-8")),
        "inventory_summary": json.loads(
            (profile_dir / "inventory_summary.json").read_text("utf-8")
        ),
        "docs": docs,
        "registry": opt("arxiv_metadata.json", {}),
        "duplicates": opt("duplicates.json", {}),
        "domain": opt("domain.json", {}),
        "parser_eval": opt("parser_eval/results.json", {}),
        "profile_run": opt("profile_run.json", {}),
    }


def _stats(values: list[float]) -> dict:
    v = sorted(values)
    if not v:
        return {}
    q = statistics.quantiles(v, n=10) if len(v) > 1 else [v[0]] * 9
    return {
        "n": len(v),
        "min": v[0],
        "p10": round(q[0], 3),
        "median": round(statistics.median(v), 3),
        "mean": round(statistics.mean(v), 3),
        "p90": round(q[8], 3),
        "max": v[-1],
        "sum": round(sum(v), 3),
    }


def _hist(values: list[float], edges: list[float]) -> list[tuple[str, int]]:
    out = []
    for lo, hi in zip(edges, edges[1:], strict=False):
        out.append((f"{lo:g}–{hi:g}", sum(1 for x in values if lo <= x < hi)))
    out.append((f"≥{edges[-1]:g}", sum(1 for x in values if x >= edges[-1])))
    return out


def _snip(text: str | None) -> str | None:
    if not text:
        return None
    return (
        text if len(text) <= ABSTRACT_SNIPPET else text[:ABSTRACT_SNIPPET].rsplit(" ", 1)[0] + "…"
    )


def _cluster_of(domain: dict) -> dict[str, dict]:
    out = {}
    for c in domain.get("clusters", {}).get("clusters", []):
        label = ", ".join(c["top_terms"][:4])
        for m in c["members"]:
            out[m] = {"cluster": c["cluster"], "cluster_top_terms": label}
    return out


def build_manifest(data: dict) -> list[dict]:
    """One record per document. Every field states its provenance via its key prefix."""
    inv = {r["arxiv_id"]: r for r in data["inventory"]}
    flags = data["duplicates"].get("quality_flags", {})
    clusters = _cluster_of(data["domain"])
    rows = []
    for doc_id, p in sorted(data["docs"].items()):
        reg = data["registry"].get(doc_id, {})
        f = inv[doc_id]
        rows.append(
            {
                "doc_id": doc_id,
                "file": f["rel_path"],
                "sha256": f["sha256"],
                "size_bytes": f["size_bytes"],
                "pages": p["pages"],
                # verified: arXiv registry
                "registry_title": reg.get("title"),
                "registry_authors": reg.get("authors"),
                "registry_published": reg.get("published"),
                "registry_updated": reg.get("updated"),
                "registry_latest_version": reg.get("latest_version"),
                "registry_primary_category": reg.get("primary_category"),
                "registry_categories": reg.get("categories"),
                "registry_doi": reg.get("doi"),
                "registry_journal_ref": reg.get("journal_ref"),
                "registry_comment": reg.get("comment"),
                "registry_abstract_snippet": _snip(reg.get("abstract")),
                # read from the PDF file itself
                "pdf_arxiv_stamp_version": p["arxiv_stamp_version"],
                "pdf_arxiv_stamp_date": p["arxiv_stamp_date"],
                "pdf_info_title": p["pdf_meta_title"],
                "pdf_info_author": p["pdf_meta_author"],
                "pdf_info_keywords": p["pdf_meta_keywords"],
                "pdf_producer": p["pdf_producer"],
                "pdf_creator": p["pdf_creator"],
                "pdf_dois_first_pages": p["dois_first_pages"],
                # heuristic extraction (not verified)
                "heuristic_title": p["title_heuristic"],
                "heuristic_abstract_found": bool(p["abstract_heuristic"]),
                "heuristic_venue_signals": p["venue_signals_page1"],
                "heuristic_keywords_line": p["keywords_line"],
                "heuristic_sections_present": p["sections_present"],
                "heuristic_academic_structure": p["academic_structure"],
                "pdf_class": p["pdf_class"],
                # inferred (unsupervised)
                "inferred_cluster": clusters.get(doc_id, {}).get("cluster"),
                "inferred_cluster_terms": clusters.get(doc_id, {}).get("cluster_top_terms"),
                "quality_flags": flags.get(doc_id, []),
            }
        )
    return rows


QUALITY_COLUMNS = [
    "doc_id",
    "pages",
    "pdf_class",
    "total_chars",
    "words",
    "chars_per_page_median",
    "image_only_pages",
    "blank_pages",
    "fragmented_pages",
    "structured_text_loss_pages",
    "garbage_ratio",
    "replacement_chars",
    "private_use_chars",
    "ligature_chars",
    "detached_diacritics",
    "line_end_hyphenations",
    "plausible_word_ratio",
    "english_stopword_ratio",
    "two_column_page_ratio",
    "order_backtracks_total",
    "has_outline",
    "outline_entries",
    "detected_heading_count",
    "academic_structure",
    "figure_captions",
    "table_captions",
    "algorithm_captions",
    "numbered_equation_lines",
    "math_font_char_ratio",
    "monospace_char_ratio",
    "footnote_pages",
    "embedded_images",
    "vector_drawing_ops",
    "reference_style",
    "reference_entries_est",
    "references_pages",
    "injection_like_phrases",
    "mupdf_warning_count",
]
INVENTORY_COLUMNS = [
    "rel_path",
    "arxiv_id",
    "size_bytes",
    "sha256",
    "detected_type",
    "pdf_version",
    "has_eof_marker",
    "open_ok_pymupdf",
    "open_ok_pypdf",
    "page_count",
    "encrypted",
    "is_valid_pdf",
    "errors",
]


def _csv(rows: list[dict], cols: list[str]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(
            {k: ("; ".join(map(str, v)) if isinstance(v, list) else v) for k, v in r.items()}
        )
    return buf.getvalue()


def quality_rows(data: dict) -> list[dict]:
    rows = []
    for _doc_id, p in sorted(data["docs"].items()):
        r = {k: p.get(k) for k in QUALITY_COLUMNS}
        r["mupdf_warning_count"] = len(p.get("mupdf_warnings", []))
        rows.append(r)
    return rows


def corpus_summary(data: dict) -> dict:
    docs = list(data["docs"].values())
    inv = data["inventory_summary"]
    pages = [d["pages"] for d in docs]
    sec = Counter(s for d in docs for s in d["sections_present"])
    reg = data["registry"]
    n = len(docs)
    return {
        "documents_profiled": n,
        "profile_failures": len(data["profile_run"].get("failed", {})),
        "files": inv["total_files"],
        "valid_pdfs": inv["valid_pdfs"],
        "invalid_or_unreadable": len(inv["invalid_or_unreadable"]),
        "total_bytes": inv["total_bytes"],
        "extensions": inv["extensions"],
        "detected_types": inv["detected_types"],
        "pdf_versions": inv["pdf_versions"],
        "size_bytes": _stats([r["size_bytes"] for r in data["inventory"]]),
        "pages": _stats(pages),
        "total_pages": sum(pages),
        "words": _stats([d["words"] for d in docs]),
        "chars": _stats([d["total_chars"] for d in docs]),
        "pdf_class": dict(Counter(d["pdf_class"] for d in docs)),
        "image_only_pages_total": sum(d["image_only_pages"] for d in docs),
        "blank_pages_total": sum(d["blank_pages"] for d in docs),
        "ocr_text_layer_docs": sum(1 for d in docs if d["ocr_text_layer_chars"]),
        "fragmented_pages_total": sum(d["fragmented_pages"] for d in docs),
        "docs_with_fragmented_pages": sum(1 for d in docs if d["fragmented_pages"]),
        "structured_text_loss_pages_total": sum(d["structured_text_loss_pages"] for d in docs),
        "structured_char_coverage": round(
            sum(p["dict_chars"] for d in docs for p in d["page_detail"])
            / max(1, sum(p["chars"] for d in docs for p in d["page_detail"])),
            4,
        ),
        "docs_with_garbage_gt_0_002": sum(1 for d in docs if d["garbage_ratio"] > 0.002),
        "garbage_ratio": _stats([d["garbage_ratio"] for d in docs]),
        "plausible_word_ratio": _stats([d["plausible_word_ratio"] for d in docs]),
        "docs_with_ligatures": sum(1 for d in docs if d["ligature_chars"]),
        "docs_with_detached_diacritics": sum(1 for d in docs if d["detached_diacritics"]),
        "line_end_hyphenations_total": sum(d["line_end_hyphenations"] for d in docs),
        "two_column_docs_gt_50pct": sum(1 for d in docs if d["two_column_page_ratio"] > 0.5),
        "two_column_pages_total": sum(d["two_column_pages"] for d in docs),
        "order_backtracks_total": sum(d["order_backtracks_total"] for d in docs),
        "docs_with_order_backtracks": sum(1 for d in docs if d["order_backtracks_total"]),
        "docs_with_repeating_margin_lines": sum(1 for d in docs if d["repeating_margin_lines"]),
        "docs_with_mupdf_warnings": sum(1 for d in docs if d["mupdf_warnings"]),
        "metadata_coverage": {
            "pdf_info_title": sum(1 for d in docs if d["pdf_meta_title"]),
            "pdf_info_author": sum(1 for d in docs if d["pdf_meta_author"]),
            "pdf_info_keywords": sum(1 for d in docs if d["pdf_meta_keywords"]),
            "arxiv_stamp": sum(1 for d in docs if d["arxiv_stamp_found"]),
            "heuristic_title": sum(1 for d in docs if d["title_heuristic"]),
            "heuristic_abstract": sum(1 for d in docs if d["abstract_heuristic"]),
            "keywords_line": sum(1 for d in docs if d["keywords_line"]),
            "doi_in_first_pages": sum(1 for d in docs if d["dois_first_pages"]),
            "venue_signal_page1": sum(1 for d in docs if d["venue_signals_page1"]),
            "registry_resolved": sum(1 for d in docs if d["doc_id"] in reg),
            "registry_doi": sum(1 for d in docs if (reg.get(d["doc_id"]) or {}).get("doi")),
            "registry_journal_ref": sum(
                1 for d in docs if (reg.get(d["doc_id"]) or {}).get("journal_ref")
            ),
            "registry_comment": sum(1 for d in docs if (reg.get(d["doc_id"]) or {}).get("comment")),
        },
        "older_than_latest_version": sorted(
            d["doc_id"]
            for d in docs
            if d["arxiv_stamp_version"]
            and (reg.get(d["doc_id"]) or {}).get("latest_version")
            and d["arxiv_stamp_version"] < reg[d["doc_id"]]["latest_version"]
        ),
        "no_arxiv_stamp": sorted(d["doc_id"] for d in docs if not d["arxiv_stamp_found"]),
        "published_year": dict(
            sorted(
                Counter(
                    (reg.get(d["doc_id"]) or {}).get("published", "????")[:4] for d in docs
                ).items()
            )
        ),
        "structure": {
            "academic_structure": sum(1 for d in docs if d["academic_structure"]),
            "has_outline": sum(1 for d in docs if d["has_outline"]),
            "references_section_found": sum(1 for d in docs if d["references_section_found"]),
            "reference_style": dict(Counter(str(d["reference_style"]) for d in docs)),
            "sections_present": dict(sec.most_common()),
        },
        "content": {
            "docs_with_figure_captions": sum(1 for d in docs if d["figure_captions"]),
            "figure_captions_total": sum(d["figure_captions"] for d in docs),
            "docs_with_table_captions": sum(1 for d in docs if d["table_captions"]),
            "table_captions_total": sum(d["table_captions"] for d in docs),
            "docs_with_algorithms": sum(1 for d in docs if d["algorithm_captions"]),
            "docs_with_numbered_equations": sum(1 for d in docs if d["numbered_equation_lines"]),
            "numbered_equation_lines_total": sum(d["numbered_equation_lines"] for d in docs),
            "docs_math_font_ratio_gt_1pct": sum(
                1 for d in docs if d["math_font_char_ratio"] > 0.01
            ),
            "docs_monospace_ratio_gt_5pct": sum(
                1 for d in docs if d["monospace_char_ratio"] > 0.05
            ),
            "docs_with_footnotes": sum(1 for d in docs if d["footnote_pages"]),
            "docs_with_embedded_images": sum(1 for d in docs if d["embedded_images"]),
            "docs_with_github_links": sum(1 for d in docs if d["github_links"]),
            "docs_with_appendix": sec.get("appendix", 0),
            "docs_with_injection_like_phrases": sum(1 for d in docs if d["injection_like_phrases"]),
            "injection_like_phrases_total": sum(d["injection_like_phrases"] for d in docs),
        },
    }


def write_reports(profile_dir: Path, out_dir: Path, profile_md: Path) -> dict:
    from rag_papers.profiling.report_markdown import render

    data = _load(profile_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(data)
    summary = corpus_summary(data)
    files = {
        out_dir / "manifest.json": json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
        out_dir / "inventory.csv": _csv(data["inventory"], INVENTORY_COLUMNS),
        out_dir / "extraction_quality.csv": _csv(quality_rows(data), QUALITY_COLUMNS),
        out_dir / "corpus_summary.json": json.dumps(summary, indent=1, ensure_ascii=False) + "\n",
        out_dir / "parser_comparison.json": json.dumps(
            data["parser_eval"], indent=1, sort_keys=True
        )
        + "\n",
        out_dir / "domain_summary.json": json.dumps(
            {k: v for k, v in data["domain"].items()}, indent=1, ensure_ascii=False
        )
        + "\n",
        out_dir / "duplicates_summary.json": json.dumps(
            {
                "exact_duplicate_groups": data["duplicates"].get("exact_duplicate_groups"),
                "near_duplicate_pairs": data["duplicates"].get("near_duplicate_pairs"),
                "boilerplate": {
                    k: v
                    for k, v in data["duplicates"].get("boilerplate", {}).items()
                    if k != "shared_ratio_by_doc"
                },
                "boilerplate_top10": dict(
                    list(
                        data["duplicates"]
                        .get("boilerplate", {})
                        .get("shared_ratio_by_doc", {})
                        .items()
                    )[:10]
                ),
                "max_overlap_top10": sorted(
                    (
                        {"doc": k, **v}
                        for k, v in data["duplicates"].get("max_overlap_per_doc", {}).items()
                    ),
                    key=lambda r: -r["containment"],
                )[:10],
                "quality_flags": data["duplicates"].get("quality_flags"),
            },
            indent=1,
            ensure_ascii=False,
        )
        + "\n",
        profile_md: render(data, summary, manifest),
    }
    for path, content in files.items():
        path.write_text(content, encoding="utf-8", newline="\n")
    return {str(p): len(c.encode("utf-8")) for p, c in files.items()}
