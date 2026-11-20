"""Metadata filters -> a retrieval plan.

Paper-level filters (title, authors, year, DOI, domain, categories, keywords, IDs) are
resolved once per query against `document_metadata_resolved` into the set of allowed
*active* files (212 papers: milliseconds). Chunk-level filters (chunk/section type, section
path, first page) become a SQL predicate over `chunks c`. Both retrievers apply the same
plan, so dense and keyword results always obey identical filters.

Values are passed as bound parameters, never interpolated; LIKE wildcards in user input
are escaped. A paper with no value for a filtered field cannot match; the plan reports how
many active papers have each filtered field (`coverage`) so sparse fields (keywords 13 %,
DOI 4 %) do not silently exclude papers without anyone noticing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from rag_papers.retrieval.types import Filters

FIELD_FOR = {
    "title": "title",
    "authors": "authors",
    "year_from": "year",
    "year_to": "year",
    "doi": "doi",
    "research_domains": "research_domain",
    "categories": "categories",
    "keywords": "keywords",
}


@dataclass
class FilterPlan:
    file_shas: list[str] | None  # None = every active file
    chunk_where: str  # SQL over alias c (chunks); always excludes parent chunks
    params: list
    excluded_types: tuple[str, ...]
    only_default_exclusions: bool  # True = no filter beyond the default type exclusions
    coverage: dict = field(default_factory=dict)  # field -> active papers having it
    matched_papers: list[str] | None = None


def like(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _meta(field_name: str, condition: str) -> str:
    return (
        "EXISTS (SELECT 1 FROM document_metadata_resolved m WHERE m.arxiv_id = f.arxiv_id"
        f" AND m.field = '{field_name}' AND {condition})"
    )


def compile_filters(conn, flt: Filters, default_exclude: tuple[str, ...]) -> FilterPlan:
    conds, params = [], []
    if flt.arxiv_ids:
        conds.append("f.arxiv_id = ANY(%s)")
        params.append(list(flt.arxiv_ids))
    if flt.title:
        conds.append(_meta("title", "(m.value #>> '{}') ILIKE %s"))
        params.append(like(flt.title))
    if flt.authors:
        conds.append(
            _meta(
                "authors",
                "EXISTS (SELECT 1 FROM jsonb_array_elements_text(m.value) a WHERE a ILIKE ANY(%s))",
            )
        )
        params.append([like(a) for a in flt.authors])
    if flt.year_from is not None:
        conds.append(_meta("year", "(m.value #>> '{}')::int >= %s"))
        params.append(flt.year_from)
    if flt.year_to is not None:
        conds.append(_meta("year", "(m.value #>> '{}')::int <= %s"))
        params.append(flt.year_to)
    if flt.doi:
        conds.append(_meta("doi", "lower(m.value #>> '{}') = lower(%s)"))
        params.append(flt.doi.strip())
    if flt.research_domains:
        conds.append(_meta("research_domain", "(m.value #>> '{}') = ANY(%s)"))
        params.append(list(flt.research_domains))
    if flt.categories:
        conds.append(
            _meta(
                "categories",
                "EXISTS (SELECT 1 FROM jsonb_array_elements_text(m.value) a WHERE a = ANY(%s))",
            )
        )
        params.append(list(flt.categories))
    if flt.keywords:
        conds.append(
            _meta(
                "keywords",
                "EXISTS (SELECT 1 FROM jsonb_array_elements_text(m.value) a WHERE a ILIKE ANY(%s))",
            )
        )
        params.append([like(k) for k in flt.keywords])

    file_shas = matched = None
    coverage: dict = {}
    if conds:
        rows = conn.execute(
            "SELECT f.sha256, f.arxiv_id FROM document_files f WHERE f.is_active AND "
            + " AND ".join(conds)
            + " ORDER BY f.arxiv_id",
            params,
        ).fetchall()
        file_shas = [r[0] for r in rows]
        matched = [r[1] for r in rows]
        used = {FIELD_FOR[k] for k in FIELD_FOR if getattr(flt, k)}
        for fld in sorted(used):
            coverage[fld] = conn.execute(
                "SELECT count(*) FROM document_files f WHERE f.is_active AND " + _meta(fld, "true"),
            ).fetchone()[0]

    excluded = default_exclude if flt.exclude_chunk_types is None else flt.exclude_chunk_types
    where, cparams = ["c.chunk_type <> 'parent'"], []
    if flt.chunk_types:
        where.append("c.chunk_type = ANY(%s)")
        cparams.append(list(flt.chunk_types))
    elif excluded:
        where.append("c.chunk_type <> ALL(%s)")
        cparams.append(list(excluded))
    if flt.section_types:
        where.append("c.section_id IN (SELECT id FROM sections WHERE section_type = ANY(%s))")
        cparams.append(list(flt.section_types))
    if flt.section_path:
        where.append("c.section_path ILIKE %s")
        cparams.append(like(flt.section_path))
    if flt.min_page is not None:
        where.append("c.page_start >= %s")
        cparams.append(flt.min_page)
    only_default = not (
        conds or flt.chunk_types or flt.section_types or flt.section_path or flt.min_page
    )
    return FilterPlan(
        file_shas=file_shas,
        chunk_where=" AND ".join(where),
        params=cparams,
        excluded_types=tuple(excluded) if not flt.chunk_types else (),
        only_default_exclusions=only_default,
        coverage=coverage,
        matched_papers=matched,
    )
