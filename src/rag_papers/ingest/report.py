"""Ingestion report and inspection queries (read-only)."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import psycopg

METADATA_FIELDS = [
    "title",
    "authors",
    "year",
    "published_at",
    "doi",
    "abstract",
    "keywords",
    "venue",
    "publisher",
    "research_domain",
    "categories",
    "document_type",
    "original_filename",
    "arxiv_version",
]


def _rows(conn, sql, params=()):
    return conn.execute(sql, params).fetchall()


def collect(conn: psycopg.Connection) -> dict:
    s: dict = {}
    s["source_status"] = dict(
        _rows(conn, "SELECT status, count(*) FROM source_files GROUP BY 1 ORDER BY 1")
    )
    s["files_seen"] = sum(s["source_status"].values())
    s["failed"] = [
        {"path": p, "error": (e or "").splitlines()[0][:300], "attempts": a}
        for p, e, a in _rows(
            conn,
            "SELECT source_path, last_error, attempts FROM"
            " source_files WHERE status = 'failed' ORDER BY 1",
        )
    ]
    s["not_processed"] = [
        {"path": p, "status": st, "reason": (e or "")[:200], "duplicate_of": d}
        for p, st, e, d in _rows(
            conn,
            "SELECT source_path, status, last_error, duplicate_of FROM"
            " source_files WHERE status IN ('unsupported','duplicate',"
            "'no_identifier') ORDER BY 1",
        )
    ]
    s["documents_active"] = _rows(conn, "SELECT count(*) FROM document_files WHERE is_active")[0][0]
    s["documents_superseded"] = _rows(
        conn, "SELECT count(*) FROM document_files WHERE NOT is_active"
    )[0][0]
    s["versions"] = dict(
        _rows(
            conn,
            "SELECT parser_version || ' / ' || chunker_version,"
            " count(*) FROM document_files WHERE is_active GROUP BY 1",
        )
    )
    s["pdf_class"] = dict(
        _rows(
            conn,
            "SELECT pdf_class, count(*) FROM document_files WHERE is_active GROUP BY 1 ORDER BY 1",
        )
    )
    act = "file_sha256 IN (SELECT sha256 FROM document_files WHERE is_active)"
    pages = [r[0] for r in _rows(conn, "SELECT page_count FROM document_files WHERE is_active")]
    s["pages"] = {
        "total": sum(pages),
        "min": min(pages, default=0),
        "median": statistics.median(pages) if pages else 0,
        "max": max(pages, default=0),
    }
    s["page_extractors"] = dict(
        _rows(
            conn,
            f"SELECT extractor, count(*) FROM pages WHERE {act}"  # noqa: S608
            " GROUP BY 1 ORDER BY 2 DESC",
        )
    )
    s["page_classes"] = dict(
        _rows(
            conn,
            f"SELECT page_class, count(*) FROM pages WHERE {act}"  # noqa: S608
            " GROUP BY 1 ORDER BY 1",
        )
    )
    s["gate_failed_pages"] = _rows(
        conn,
        f"SELECT count(*) FROM pages WHERE {act}"  # noqa: S608
        " AND NOT gate_passed",
    )[0][0]
    s["unreadable_pages"] = [
        {"paper": a, "page": p, "class": c, "extractor": e, "chars": n}
        for a, p, c, e, n in _rows(
            conn,
            f"""SELECT f.arxiv_id, p.page_number, p.page_class,
                p.extractor, length(p.clean_text) FROM pages p JOIN document_files f
                ON f.sha256 = p.file_sha256 WHERE p.{act} AND (p.page_class <> 'text'
                OR length(p.clean_text) < 50) ORDER BY 1, 2""",
        )
    ]  # noqa: S608
    s["blocks"] = dict(
        _rows(
            conn,
            f"SELECT block_type, count(*) FROM blocks WHERE {act}"  # noqa: S608
            " GROUP BY 1 ORDER BY 2 DESC",
        )
    )
    s["heading_sources"] = dict(
        _rows(
            conn,
            f"SELECT heading_source, count(*) FROM sections"  # noqa: S608
            f" WHERE {act} GROUP BY 1 ORDER BY 2 DESC",
        )
    )
    s["section_types"] = dict(
        _rows(
            conn,
            f"SELECT section_type, count(*) FROM sections"  # noqa: S608
            f" WHERE {act} GROUP BY 1 ORDER BY 2 DESC",
        )
    )
    s["papers_with_references_section"] = _rows(
        conn,
        f"SELECT count(DISTINCT file_sha256) FROM sections WHERE {act}"  # noqa: S608
        " AND section_type = 'references'",
    )[0][0]
    s["papers_heuristic_headings"] = _rows(
        conn,
        f"SELECT count(DISTINCT file_sha256) FROM sections WHERE {act}"  # noqa: S608
        " AND heading_source = 'font_heuristic'",
    )[0][0]
    s["chunk_types"] = dict(
        _rows(
            conn,
            f"SELECT chunk_type, count(*) FROM chunks WHERE {act}"  # noqa: S608
            " GROUP BY 1 ORDER BY 2 DESC",
        )
    )
    sizes = [
        r[0]
        for r in _rows(
            conn,
            f"SELECT token_count FROM chunks WHERE {act}"  # noqa: S608
            " AND chunk_type <> 'parent' ORDER BY 1",
        )
    ]
    psizes = [
        r[0]
        for r in _rows(
            conn,
            f"SELECT token_count FROM chunks WHERE {act}"  # noqa: S608
            " AND chunk_type = 'parent' ORDER BY 1",
        )
    ]

    def dist(v):
        return {
            "count": len(v),
            "mean": round(statistics.mean(v), 1) if v else 0,
            "p50": v[len(v) // 2] if v else 0,
            "p95": v[int(0.95 * len(v)) - 1] if v else 0,
            "max": max(v, default=0),
        }

    s["child_chunk_tokens"] = dist(sizes)
    s["parent_chunk_tokens"] = dist(psizes)
    s["chunks_per_paper"] = dist(
        sorted(
            r[0]
            for r in _rows(
                conn,
                f"SELECT count(*) FROM chunks WHERE {act} AND chunk_type <> 'parent'"  # noqa: S608
                " GROUP BY file_sha256",
            )
        )
    )
    s["split_chunks"] = _rows(
        conn,
        f"SELECT count(*) FROM chunks WHERE {act}"  # noqa: S608
        " AND (metadata->>'split_parts')::int > 1",
    )[0][0]
    n = s["documents_active"] or 1
    cov = {}
    for f in METADATA_FIELDS:
        rows = dict(
            _rows(
                conn,
                "SELECT source, count(DISTINCT arxiv_id) FROM document_metadata"
                " WHERE field = %s GROUP BY 1",
                (f,),
            )
        )
        resolved = _rows(
            conn, "SELECT count(*) FROM document_metadata_resolved WHERE field = %s", (f,)
        )[0][0]
        cov[f] = {
            "resolved": resolved,
            "resolved_pct": round(100 * resolved / n, 1),
            "by_source": rows,
        }
    s["metadata_coverage"] = cov
    s["warnings_by_code"] = [
        {"code": c, "severity": sv, "count": k, "papers": p}
        for c, sv, k, p in _rows(
            conn,
            "SELECT code, severity, count(*), count(DISTINCT"
            " source_path) FROM ingestion_warnings w WHERE"
            f" w.{act} GROUP BY 1, 2 ORDER BY 3 DESC",
        )
    ]  # noqa: S608
    s["runs"] = [
        {"id": i, "status": st, "stats": {k: v for k, v in (stats or {}).items() if k != "failed"}}
        for i, st, stats in _rows(
            conn, "SELECT id, status, stats FROM ingestion_runs ORDER BY id DESC LIMIT 5"
        )
    ]
    return s


def write_report(conn: psycopg.Connection, out_dir: Path) -> Path:
    s = collect(conn)
    out_dir.mkdir(parents=True, exist_ok=True)
    stable = {k: v for k, v in s.items() if k != "runs"}
    (out_dir / "ingestion_summary.json").write_text(
        json.dumps(stable, indent=1, sort_keys=True, default=str) + "\n", "utf-8"
    )
    md = render(s)
    path = out_dir / "INGESTION_REPORT.md"
    path.write_text(md, encoding="utf-8", newline="\n")
    return path


def _t(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c).replace("|", r"\|") for c in r) + " |" for r in rows]
    return "\n".join(out)


def render(s: dict) -> str:
    L = [
        "# Ingestion Report\n",
        "> Generated by `python -m rag_papers.ingest report` from the ingestion database. "
        "Do not edit by hand.\n",
        "## Documents\n",
        _t(
            ["Measure", "Value"],
            [
                ["Files seen by discovery", s["files_seen"]],
                *[[f"Status after latest run: {k}", v] for k, v in s["source_status"].items()],
                ["Active processed documents", s["documents_active"]],
                ["Superseded file versions", s["documents_superseded"]],
                ["PDF class", ", ".join(f"{k}: {v}" for k, v in s["pdf_class"].items())],
                [
                    "Parser / chunker versions",
                    "; ".join(f"`{k}`: {v}" for k, v in s["versions"].items()),
                ],
            ],
        ),
        "",
    ]
    L += [
        "### Failed documents\n",
        _t(
            ["File", "Attempts", "Error"],
            [[f["path"], f["attempts"], f["error"]] for f in s["failed"]],
        )
        if s["failed"]
        else "None.",
        "",
    ]
    L += [
        "### Not processed (by design)\n",
        _t(
            ["File", "Status", "Reason / duplicate of"],
            [
                [n["path"], n["status"], n["duplicate_of"] or n["reason"]]
                for n in s["not_processed"]
            ],
        )
        if s["not_processed"]
        else "None.",
        "",
    ]
    p = s["pages"]
    L += [
        "## Pages and extraction\n",
        _t(
            ["Measure", "Value"],
            [
                [
                    "Pages (total / min / median / max per paper)",
                    f"{p['total']:,} / {p['min']} / {p['median']} / {p['max']}",
                ],
                [
                    "Extractor used per page",
                    ", ".join(f"{k}: {v:,}" for k, v in s["page_extractors"].items()),
                ],
                ["Page classes", ", ".join(f"{k}: {v:,}" for k, v in s["page_classes"].items())],
                [
                    "Pages failing the quality gate (fallback/garbage/OCR failure)",
                    s["gate_failed_pages"],
                ],
                ["Blocks by type", ", ".join(f"{k}: {v:,}" for k, v in s["blocks"].items())],
            ],
        ),
        "",
        "### Pages with little or no usable text\n",
        _t(
            ["Paper", "Page", "Class", "Extractor", "Clean chars"],
            [
                [u["paper"], u["page"], u["class"], u["extractor"], u["chars"]]
                for u in s["unreadable_pages"]
            ],
        )
        if s["unreadable_pages"]
        else "None.",
        "",
    ]
    L += [
        "## Structure\n",
        _t(
            ["Measure", "Value"],
            [
                [
                    "Section heading sources",
                    ", ".join(f"{k}: {v:,}" for k, v in s["heading_sources"].items()),
                ],
                ["Papers using heuristic headings", s["papers_heuristic_headings"]],
                ["Section types", ", ".join(f"{k}: {v:,}" for k, v in s["section_types"].items())],
                ["Papers with a bibliography section", s["papers_with_references_section"]],
            ],
        ),
        "",
    ]
    c, pc, cpp = s["child_chunk_tokens"], s["parent_chunk_tokens"], s["chunks_per_paper"]
    L += [
        "## Chunks\n",
        _t(
            ["Measure", "Value"],
            [
                [
                    "Child chunks (count / mean / p50 / p95 / max tokens)",
                    f"{c['count']:,} / {c['mean']} / {c['p50']} / {c['p95']} / {c['max']}",
                ],
                [
                    "Parent chunks (count / mean / max tokens)",
                    f"{pc['count']:,} / {pc['mean']} / {pc['max']}",
                ],
                [
                    "Child chunks per paper (median / mean / max)",
                    f"{cpp['p50']} / {cpp['mean']} / {cpp['max']}",
                ],
                ["Child chunks that are a split paragraph", s["split_chunks"]],
                ["Chunk types", ", ".join(f"{k}: {v:,}" for k, v in s["chunk_types"].items())],
            ],
        ),
        "",
    ]
    L += [
        "## Metadata coverage\n",
        "Resolved = highest-priority value (manual > arXiv registry > PDF info > PDF text > "
        "derived). Missing fields have no value from any source; nothing is guessed.\n",
        _t(
            ["Field", "Resolved", "%", "By source (papers)"],
            [
                [
                    f,
                    v["resolved"],
                    v["resolved_pct"],
                    ", ".join(f"{k}: {n}" for k, n in sorted(v["by_source"].items())) or "—",
                ]
                for f, v in s["metadata_coverage"].items()
            ],
        ),
        "",
    ]
    L += [
        "## Warnings\n",
        _t(
            ["Code", "Severity", "Occurrences", "Papers"],
            [[w["code"], w["severity"], w["count"], w["papers"]] for w in s["warnings_by_code"]],
        )
        if s["warnings_by_code"]
        else "None.",
        "",
    ]
    return "\n".join(L).rstrip() + "\n"
