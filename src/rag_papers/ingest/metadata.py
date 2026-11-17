"""Metadata extraction with provenance. Each value records where it came from and how far it
can be trusted; nothing is invented. A field with no value from any source stays missing
(no row) and shows up in the coverage report.

Sources: arxiv_registry (verified, describes the *latest* arXiv version), pdf_info (PDF
Info dictionary), pdf_text (heuristics on extracted text), derived (computed from other
facts, with the reasoning in `note`). Manual corrections are added later via the CLI and
take priority in the `document_metadata_resolved` view.
"""

from __future__ import annotations

import re
from pathlib import Path

from rag_papers.ingest.models import ExtractedDocument, MetadataValue
from rag_papers.profiling import arxiv_meta
from rag_papers.profiling.pdf_profile import ARXIV_STAMP, DOI, VENUE_PATTERNS

COMMENT_VENUE = re.compile(
    r"\b(NeurIPS|ICML|ICLR|ACL|EMNLP|NAACL|EACL|COLING|AAAI|IJCAI|KDD|CVPR|ICCV|ECCV|"
    r"USENIX Security|CCS|S&P|NDSS|COLM|TMLR|FAccT|AIES|SaTML|AISTATS|UAI|CoRL|ICRA|IROS)"
    r"(?:\s*'?\s*(\d{2,4}))?",
    re.I,
)
WORKSHOP = re.compile(r"\bworkshop\b", re.I)
KEYWORDS_LINE = re.compile(r"^(?:keywords|index terms|key words)\s*[:—-]\s*(.+)$", re.I)


def load_registry(ids: list[str], cache_dir: Path, offline: bool) -> dict[str, dict]:
    """Registry records for `ids`: every cached Atom file is parsed first; only IDs still
    missing are fetched (unless offline). Missing IDs are simply absent from the result."""
    records: dict[str, dict] = {}
    if cache_dir.is_dir():
        for f in sorted(cache_dir.glob("*.xml")):
            records.update(arxiv_meta.parse_feed(f.read_bytes()))
    missing = sorted(set(ids) - set(records))
    if missing and not offline:
        records.update(arxiv_meta.fetch_all(missing, cache_dir))
    return {i: records[i] for i in ids if i in records}


def _split_authors(raw: str) -> list[str]:
    parts = re.split(r"\s*(?:;|,|\band\b|&)\s*", raw)
    return [p.strip() for p in parts if len(p.strip()) > 1]


def _title_from_text(doc: ExtractedDocument) -> str | None:
    page1 = [
        b
        for b in doc.blocks
        if b.page_number == 1
        and b.font_size
        and b.bbox
        and b.block_type in {"paragraph", "heading"}
        and not b.rotated
        and b.bbox[1] < 0.5 * doc.pages[0].height
        and re.search(r"[A-Za-z]{3}", b.text)
        and not re.search(r"published as|preprint|under review|proceedings|workshop", b.text, re.I)
    ]
    if not page1:
        return None
    top = max(b.font_size for b in page1)
    parts = [b.text for b in page1 if abs(b.font_size - top) <= 0.6]
    title = re.sub(r"\s+", " ", " ".join(parts)).strip()
    return title[:500] or None


def _abstract_from_text(doc: ExtractedDocument) -> str | None:
    idx = {s.index for s in doc.sections if s.section_type == "abstract"}
    text = " ".join(
        b.text
        for b in doc.blocks
        if b.section_index in idx and b.block_type not in {"heading", "margin"} and b.text
    )
    text = re.sub(r"^\s*abstract\b[\s.:—–-]*", "", text, flags=re.I).strip()
    return text if len(text) >= 100 else None


def extract_metadata(doc: ExtractedDocument, registry: dict | None) -> list[MetadataValue]:
    out: list[MetadataValue] = []

    def add(field, value, source, confidence, note=None):
        if value not in (None, "", [], {}):
            out.append(MetadataValue(field, value, source, confidence, note))

    add(
        "original_filename",
        doc.source.source_path,
        "derived",
        "verified",
        "path relative to DATASET_DIR",
    )
    first_pages = "\n".join(p.raw_text for p in doc.pages[:2])

    if registry:
        add("title", registry.get("title"), "arxiv_registry", "verified")
        add("authors", registry.get("authors"), "arxiv_registry", "verified")
        add(
            "abstract",
            registry.get("abstract"),
            "arxiv_registry",
            "verified",
            "describes the latest arXiv version",
        )
        add(
            "published_at",
            registry.get("published"),
            "arxiv_registry",
            "verified",
            "first arXiv version",
        )
        if registry.get("published"):
            add(
                "year",
                int(registry["published"][:4]),
                "arxiv_registry",
                "verified",
                "year of first arXiv version",
            )
        add("doi", registry.get("doi"), "arxiv_registry", "verified")
        add("venue", registry.get("journal_ref"), "arxiv_registry", "verified", "journal_ref")
        add(
            "research_domain",
            registry.get("primary_category"),
            "arxiv_registry",
            "verified",
            "arXiv primary category",
        )
        add("categories", registry.get("categories"), "arxiv_registry", "verified")
        add(
            "arxiv_version",
            registry.get("latest_version"),
            "arxiv_registry",
            "verified",
            "latest version on arXiv (may differ from the ingested PDF)",
        )
        comment = registry.get("comment") or ""
        if (m := COMMENT_VENUE.search(comment)) and not registry.get("journal_ref"):
            venue = m.group(1) + (f" {m.group(2)}" if m.group(2) else "")
            if WORKSHOP.search(comment):
                venue += " (workshop)"
            add("venue", venue, "derived", "medium", f"parsed from arXiv comment: {comment[:200]}")

    info = doc.pdf_info
    add("title", (info.get("title") or "").strip() or None, "pdf_info", "medium")
    if info.get("author"):
        add(
            "authors",
            _split_authors(info["author"]),
            "pdf_info",
            "medium",
            f"split from PDF Author field: {info['author'][:200]}",
        )
    if info.get("keywords"):
        add(
            "keywords",
            [k.strip() for k in re.split(r"[;,]", info["keywords"]) if k.strip()],
            "pdf_info",
            "high",
        )

    add("title", _title_from_text(doc), "pdf_text", "medium", "largest font, top of page 1")
    add("abstract", _abstract_from_text(doc), "pdf_text", "medium", "Abstract section text")
    dois = sorted(set(DOI.findall(first_pages)))
    if dois:
        add("doi", dois[0], "pdf_text", "high", f"DOI pattern on pages 1-2 ({len(dois)} found)")
    for line in first_pages.splitlines():
        if m := KEYWORDS_LINE.match(line.strip()):
            add(
                "keywords",
                [k.strip() for k in re.split(r"[;,·]", m.group(1)) if k.strip()],
                "pdf_text",
                "medium",
                "Keywords line on pages 1-2",
            )
            break
    page1 = doc.pages[0].raw_text if doc.pages else ""
    venues = [name for name, pat in VENUE_PATTERNS if pat.search(page1)]
    if venues:
        add("venue", ", ".join(venues), "pdf_text", "low", "venue words on page 1")
    stamp = ARXIV_STAMP.search(page1)
    if stamp:
        add(
            "arxiv_version",
            int(stamp.group("version")),
            "pdf_text",
            "high",
            f"arXiv margin stamp of the ingested PDF ({stamp.group('date')})",
        )
        add(
            "year",
            int(stamp.group("date")[-4:]),
            "pdf_text",
            "high",
            "date of the ingested arXiv version (margin stamp)",
        )
    if doc.source.document_id:
        yy = int(doc.source.document_id[:2])
        add("year", 2000 + yy, "derived", "high", "first-submission year from the arXiv ID (YYMM)")

    add("document_type", *_document_type(doc, registry, venues))
    return out


def _document_type(
    doc: ExtractedDocument, registry: dict | None, venues: list[str]
) -> tuple[str, str, str, str]:
    types = {s.section_type for s in doc.sections}
    if registry and (registry.get("journal_ref") or registry.get("doi")):
        return "published_article", "derived", "medium", "registry has journal_ref/DOI"
    if not ({"abstract", "references"} & types) and doc.page_count >= 30:
        return "report", "derived", "low", "long document without abstract/bibliography"
    if registry and COMMENT_VENUE.search(registry.get("comment") or ""):
        return "conference_or_workshop_paper", "derived", "medium", "venue named in arXiv comment"
    if any(v not in {"Preprint/under review"} for v in venues):
        return "conference_or_workshop_paper", "derived", "low", "venue words on page 1"
    return "preprint", "derived", "medium", "arXiv preprint without venue evidence"
