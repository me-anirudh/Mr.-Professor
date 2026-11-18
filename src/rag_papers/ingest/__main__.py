"""Ingestion CLI.

    python -m rag_papers.ingest run [--only ID ...] [--limit N] [--force] [--workers N]
                                    [--config ingest.toml] [--offline-metadata]
                                    [--no-ocr] [--no-tables]
    python -m rag_papers.ingest status
    python -m rag_papers.ingest report [--out docs/ingestion]
    python -m rag_papers.ingest inspect doc   <arxiv_id>
    python -m rag_papers.ingest inspect chunk <chunk_id>
    python -m rag_papers.ingest inspect page  <arxiv_id> <page>
    python -m rag_papers.ingest metadata show <arxiv_id>
    python -m rag_papers.ingest metadata set  <arxiv_id> <field> <json-value> [--note TEXT]

Uses DATASET_DIR / DATA_DIR / DATABASE_URL from .env (DATABASE_URL may be pgserver:<dir>).
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap

from rag_papers.config import REPO_ROOT, load_service_settings, load_settings
from rag_papers.db import migrate
from rag_papers.db.connection import connect
from rag_papers.ingest import report, store
from rag_papers.ingest.config import load_ingest_config
from rag_papers.ingest.pipeline import run_ingestion


def _conn():
    return connect(load_service_settings().database_url)


def cmd_run(a) -> int:
    paths = load_settings()
    cfg = load_ingest_config(
        a.config,
        workers=a.workers,
        offline_metadata=True if a.offline_metadata else None,
        ocr_enabled=False if a.no_ocr else None,
        tables_enabled=False if a.no_tables else None,
    )
    with _conn() as conn:
        res = run_ingestion(
            conn,
            paths.dataset_dir,
            cfg,
            paths.profile_dir / "arxiv_raw",
            only=set(a.only) if a.only else None,
            limit=a.limit,
            force=a.force,
            log=lambda msg: print(msg, flush=True),  # progress visible when redirected
        )
    print(f"run {res.run_id} finished in {res.seconds}s: {dict(res.counts)}")
    for path, err in res.failed.items():
        print(f"  failed: {path}: {err}")
    return 1 if res.failed else 0


def cmd_status(_a) -> int:
    with _conn() as conn:
        migrate.apply(conn)
        s = report.collect(conn)
    print(
        json.dumps(
            {
                k: s[k]
                for k in (
                    "source_status",
                    "documents_active",
                    "pages",
                    "child_chunk_tokens",
                    "runs",
                )
            },
            indent=1,
            default=str,
        )
    )
    return 0


def cmd_report(a) -> int:
    with _conn() as conn:
        path = report.write_report(conn, REPO_ROOT / a.out)
    print(f"wrote {path.relative_to(REPO_ROOT)}")
    return 0


def cmd_inspect(a) -> int:
    with _conn() as conn:
        if a.what == "doc":
            doc = conn.execute(
                "SELECT f.sha256, f.source_path, f.page_count, f.pdf_class, f.ingested_version,"
                " f.parser_version, f.chunker_version FROM document_files f WHERE f.arxiv_id = %s"
                " AND f.is_active",
                (a.args[0],),
            ).fetchone()
            if not doc:
                print("not found")
                return 1
            print(
                dict(
                    zip(
                        [
                            "sha256",
                            "source_path",
                            "pages",
                            "pdf_class",
                            "ingested_version",
                            "parser",
                            "chunker",
                        ],
                        doc,
                        strict=True,
                    )
                )
            )
            for f, v, src, conf in conn.execute(
                "SELECT field, value, source, confidence FROM document_metadata_resolved"
                " WHERE arxiv_id = %s ORDER BY field",
                (a.args[0],),
            ):
                print(f"  {f:18} [{src}/{conf}] {json.dumps(v)[:110]}")
            print("sections:")
            for lvl, head, typ, p0, p1, n in conn.execute(
                "SELECT s.level, s.heading, s.section_type, s.page_start, s.page_end,"
                " (SELECT count(*) FROM chunks c WHERE c.section_id = s.id AND"
                " c.chunk_type <> 'parent') FROM sections s WHERE s.file_sha256 = %s"
                " ORDER BY s.ordinal",
                (doc[0],),
            ):
                print(f"  {'  ' * lvl}{head[:70]} [{typ}, p{p0}-{p1}, {n} chunks]")
        elif a.what == "chunk":
            row = conn.execute(
                "SELECT c.arxiv_id, f.ingested_version, c.chunk_type, c.section_path,"
                " c.page_start, c.page_end, c.token_count, c.block_start, c.block_end, c.text,"
                " c.metadata, c.file_sha256, c.parent_chunk_id FROM chunks c JOIN document_files f"
                " ON f.sha256 = c.file_sha256 WHERE c.id = %s",
                (int(a.args[0]),),
            ).fetchone()
            if not row:
                print("not found")
                return 1
            print(
                f"arXiv:{row[0]}v{row[1]} | {row[2]} | {row[3]} | pages {row[4]}-{row[5]} |"
                f" {row[6]} tokens | blocks {row[7]}-{row[8]} | parent {row[12]}"
            )
            print(textwrap.indent(textwrap.fill(row[9][:2000], 100), "  "))
            print("source blocks:")
            for o, pg, typ, ex, bbox, raw in conn.execute(
                "SELECT doc_ordinal, page_number, block_type, extractor, bbox, raw_text"
                " FROM blocks WHERE file_sha256 = %s AND doc_ordinal = ANY(%s)"
                " ORDER BY doc_ordinal",
                (row[11], row[10]["block_ordinals"]),
            ):
                print(f"  #{o} p{pg} {typ} {ex} bbox={bbox}: {raw[:90]!r}")
        elif a.what == "page":
            row = conn.execute(
                "SELECT p.extractor, p.page_class, p.gate_passed, p.raw_text, p.clean_text FROM"
                " pages p JOIN document_files f ON f.sha256 = p.file_sha256 WHERE f.arxiv_id = %s"
                " AND f.is_active AND p.page_number = %s",
                (a.args[0], int(a.args[1])),
            ).fetchone()
            if not row:
                print("not found")
                return 1
            print(f"extractor={row[0]} class={row[1]} gate_passed={row[2]}")
            print("--- raw ---\n" + row[3][:3000] + "\n--- clean ---\n" + row[4][:3000])
    return 0


def cmd_metadata(a) -> int:
    with _conn() as conn:
        if a.action == "set":
            store.set_manual_metadata(conn, a.arxiv_id, a.field, json.loads(a.value), a.note)
            print("saved manual value")
        for f, v, src, conf, note in conn.execute(
            "SELECT field, value, source, confidence, note FROM document_metadata"
            " WHERE arxiv_id = %s ORDER BY field, source",
            (a.arxiv_id,),
        ):
            print(
                f"{f:18} {src:15} {conf:9} {json.dumps(v)[:80]}"
                + (f"  ({note[:60]})" if note else "")
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m rag_papers.ingest", description="Research-paper ingestion pipeline"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="discover and process documents (incremental)")
    r.add_argument("--only", nargs="*", help="arXiv IDs or source paths to restrict to")
    r.add_argument("--limit", type=int)
    r.add_argument("--force", action="store_true", help="reprocess even if unchanged")
    r.add_argument("--workers", type=int)
    r.add_argument("--config", help="TOML file with [gate]/[chunk] settings")
    r.add_argument("--offline-metadata", action="store_true")
    r.add_argument("--no-ocr", action="store_true")
    r.add_argument("--no-tables", action="store_true")
    r.set_defaults(fn=cmd_run)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    rp = sub.add_parser("report")
    rp.add_argument("--out", default="docs/ingestion")
    rp.set_defaults(fn=cmd_report)
    i = sub.add_parser("inspect")
    i.add_argument("what", choices=["doc", "chunk", "page"])
    i.add_argument("args", nargs="+")
    i.set_defaults(fn=cmd_inspect)
    m = sub.add_parser("metadata")
    m.add_argument("action", choices=["show", "set"])
    m.add_argument("arxiv_id")
    m.add_argument("field", nargs="?")
    m.add_argument("value", nargs="?", help="JSON value, e.g. '\"ICML 2024\"'")
    m.add_argument("--note")
    m.set_defaults(fn=cmd_metadata)
    a = ap.parse_args(argv)
    if a.cmd == "metadata" and a.action == "set" and (a.field is None or a.value is None):
        ap.error("metadata set needs <field> <json-value>")
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
