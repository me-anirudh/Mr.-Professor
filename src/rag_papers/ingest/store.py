"""Database persistence for the ingestion pipeline (the only module that writes to the DB).

`store_document` writes one document atomically (single transaction): a crash mid-run loses
at most the document in flight; every committed document is a checkpoint. Re-storing the
same file replaces its derived rows (pages/sections/blocks/chunks) instead of duplicating
them; manual metadata corrections are preserved.
"""

from __future__ import annotations

import hashlib
import json

import psycopg
from psycopg.types.json import Jsonb

from rag_papers.ingest.config import IngestConfig
from rag_papers.ingest.models import ExtractedDocument, IngestWarning, SourceFile


def start_run(conn: psycopg.Connection, cfg: IngestConfig, args: dict) -> int:
    with conn.transaction():
        run_id = conn.execute(
            "INSERT INTO ingestion_runs (pipeline_version, config) VALUES (%s, %s) RETURNING id",
            (
                f"parser {cfg.parser_version_tag()} / chunker {cfg.chunker_version_tag()}",
                Jsonb({"config_hash": cfg.config_hash(), "args": args}),
            ),
        ).fetchone()[0]
    return run_id


def finish_run(
    conn: psycopg.Connection, run_id: int, status: str, stats: dict, error: str | None = None
) -> None:
    with conn.transaction():
        conn.execute(
            "UPDATE ingestion_runs SET finished_at = now(), status = %s, stats = %s,"
            " error = %s WHERE id = %s",
            (status, Jsonb(stats), error, run_id),
        )


def file_state(conn: psycopg.Connection, sha256: str) -> dict | None:
    row = conn.execute(
        "SELECT arxiv_id, parser_version, chunker_version, is_active"
        " FROM document_files WHERE sha256 = %s",
        (sha256,),
    ).fetchone()
    return (
        None
        if row is None
        else dict(
            zip(("arxiv_id", "parser_version", "chunker_version", "is_active"), row, strict=True)
        )
    )


def record_source(
    conn: psycopg.Connection,
    src: SourceFile,
    status: str,
    run_id: int,
    error: str | None = None,
    attempts: int | None = None,
) -> None:
    with conn.transaction():
        conn.execute(
            """INSERT INTO source_files (source_path, sha256, size_bytes, extension, detected_type,
                   document_id, status, duplicate_of, attempts, last_error, last_run_id)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, COALESCE(%s, 0), %s, %s)
               ON CONFLICT (source_path) DO UPDATE SET
                   sha256 = EXCLUDED.sha256, size_bytes = EXCLUDED.size_bytes,
                   detected_type = EXCLUDED.detected_type, document_id = EXCLUDED.document_id,
                   status = EXCLUDED.status, duplicate_of = EXCLUDED.duplicate_of,
                   attempts = COALESCE(%s, source_files.attempts),
                   last_error = EXCLUDED.last_error, last_run_id = EXCLUDED.last_run_id,
                   updated_at = now()""",
            (
                src.source_path,
                src.sha256,
                src.size_bytes,
                src.extension,
                src.detected_type,
                src.document_id,
                status,
                src.duplicate_of,
                attempts,
                error,
                run_id,
                attempts,
            ),
        )


def record_warnings(
    conn: psycopg.Connection,
    run_id: int,
    source_path: str,
    sha256: str | None,
    warnings: list[IngestWarning],
) -> None:
    if not warnings:
        return
    with conn.cursor().copy(
        "COPY ingestion_warnings (run_id, source_path, file_sha256, page_number, stage, code,"
        " severity, message) FROM STDIN"
    ) as cp:
        for w in warnings:
            cp.write_row(
                (
                    run_id,
                    source_path,
                    sha256,
                    w.page_number,
                    w.stage,
                    w.code,
                    w.severity,
                    w.message[:2000],
                )
            )


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def store_document(
    conn: psycopg.Connection,
    run_id: int,
    doc: ExtractedDocument,
    registry: dict | None,
    cfg: IngestConfig,
) -> dict:
    src = doc.source
    sha = src.sha256
    with conn.transaction():
        reg = registry or {}
        conn.execute(
            """INSERT INTO documents (arxiv_id, title, authors, abstract, published_at,
                   registry_updated_at, registry_latest_version, primary_category, categories,
                   doi, journal_ref, comment, registry_fetched_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                       CASE WHEN %s THEN now() END)
               ON CONFLICT (arxiv_id) DO UPDATE SET
                   title = EXCLUDED.title, authors = EXCLUDED.authors,
                   abstract = EXCLUDED.abstract, published_at = EXCLUDED.published_at,
                   registry_updated_at = EXCLUDED.registry_updated_at,
                   registry_latest_version = EXCLUDED.registry_latest_version,
                   primary_category = EXCLUDED.primary_category,
                   categories = EXCLUDED.categories, doi = EXCLUDED.doi,
                   journal_ref = EXCLUDED.journal_ref, comment = EXCLUDED.comment,
                   registry_fetched_at = EXCLUDED.registry_fetched_at""",
            (
                src.document_id,
                reg.get("title"),
                reg.get("authors"),
                reg.get("abstract"),
                reg.get("published"),
                reg.get("updated"),
                reg.get("latest_version"),
                reg.get("primary_category"),
                reg.get("categories") or [],
                reg.get("doi"),
                reg.get("journal_ref"),
                reg.get("comment"),
                bool(registry),
            ),
        )
        # A new file version of the same paper supersedes the previously active one.
        conn.execute(
            "UPDATE document_files SET is_active = false WHERE arxiv_id = %s"
            " AND sha256 <> %s AND is_active",
            (src.document_id, sha),
        )
        conn.execute(
            """INSERT INTO document_files (sha256, arxiv_id, ingested_version, source_path,
                   size_bytes, page_count, pdf_class, quality_flags, is_active, ingestion_run_id,
                   parser_version, chunker_version, config_hash, processed_at, warning_count)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, true, %s, %s, %s, %s, now(), %s)
               ON CONFLICT (sha256) DO UPDATE SET
                   arxiv_id = EXCLUDED.arxiv_id, ingested_version = EXCLUDED.ingested_version,
                   source_path = EXCLUDED.source_path, page_count = EXCLUDED.page_count,
                   pdf_class = EXCLUDED.pdf_class, quality_flags = EXCLUDED.quality_flags,
                   is_active = true, ingestion_run_id = EXCLUDED.ingestion_run_id,
                   parser_version = EXCLUDED.parser_version,
                   chunker_version = EXCLUDED.chunker_version,
                   config_hash = EXCLUDED.config_hash, processed_at = now(),
                   warning_count = EXCLUDED.warning_count""",
            (
                sha,
                src.document_id,
                doc.ingested_version,
                src.source_path,
                src.size_bytes,
                doc.page_count,
                doc.pdf_class,
                sorted({w.code for w in doc.warnings if w.severity != "info"}),
                run_id,
                cfg.parser_version_tag(),
                cfg.chunker_version_tag(),
                cfg.config_hash(),
                len(doc.warnings),
            ),
        )
        # Replace derived rows (idempotent re-processing; never duplicates).
        for table in ("chunks", "blocks", "sections", "pages"):
            conn.execute(f"DELETE FROM {table} WHERE file_sha256 = %s", (sha,))  # noqa: S608
        conn.execute("DELETE FROM ingestion_warnings WHERE file_sha256 = %s", (sha,))
        with conn.cursor().copy(
            "COPY pages (file_sha256, page_number, extractor, plain_chars, structured_chars,"
            " single_char_line_ratio, garbage_ratio, gate_passed, raw_text, clean_text,"
            " page_class, image_coverage, width, height) FROM STDIN"
        ) as cp:
            for p in doc.pages:
                cp.write_row(
                    (
                        sha,
                        p.page_number,
                        p.extractor,
                        p.plain_chars,
                        p.structured_chars,
                        p.single_char_line_ratio,
                        p.garbage_ratio,
                        p.gate_passed,
                        p.raw_text.replace("\x00", ""),
                        p.clean_text.replace("\x00", ""),
                        p.page_class,
                        p.image_coverage,
                        p.width,
                        p.height,
                    )
                )
        section_ids: dict[int, int] = {}
        for s in doc.sections:  # parents precede children, so parent ids exist
            section_ids[s.index] = conn.execute(
                """INSERT INTO sections (file_sha256, parent_id, ordinal, level, heading,
                       section_type, heading_source, page_start, page_end)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                (
                    sha,
                    section_ids.get(s.parent_index) if s.parent_index is not None else None,
                    s.index,
                    min(s.level, 6),
                    s.heading[:1000],
                    s.section_type,
                    s.heading_source,
                    s.page_start,
                    s.page_end,
                ),
            ).fetchone()[0]
        with conn.cursor().copy(
            "COPY blocks (file_sha256, doc_ordinal, page_number, block_type, raw_text, text,"
            " bbox, font_size, is_bold, extractor, section_id, metadata) FROM STDIN"
        ) as cp:
            for b in doc.blocks:
                cp.write_row(
                    (
                        sha,
                        b.doc_ordinal,
                        b.page_number,
                        b.block_type,
                        b.raw_text.replace("\x00", ""),
                        b.text.replace("\x00", ""),
                        list(b.bbox) if b.bbox else None,
                        b.font_size,
                        b.is_bold,
                        b.extractor,
                        section_ids.get(b.section_index),
                        json.dumps(
                            {
                                **b.metadata,
                                "is_italic": b.is_italic,
                                "heading_level": b.heading_level,
                            }
                        ),
                    )
                )
        chunk_ids: dict[int, int] = {}
        for c in doc.chunks:  # parents are created before their children
            chunk_ids[c.ordinal] = conn.execute(
                """INSERT INTO chunks (file_sha256, arxiv_id, section_id, parent_chunk_id,
                       ordinal, chunk_type, section_path, text, page_start, page_end,
                       token_count, content_sha256, metadata, block_start, block_end,
                       chunker_version)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                   RETURNING id""",
                (
                    sha,
                    src.document_id,
                    section_ids.get(c.section_index),
                    chunk_ids.get(c.parent_ordinal) if c.parent_ordinal is not None else None,
                    c.ordinal,
                    c.chunk_type,
                    c.section_path,
                    c.text.replace("\x00", ""),
                    c.page_start,
                    c.page_end,
                    max(1, c.token_count),
                    _sha(c.text),
                    Jsonb(c.metadata),
                    c.block_start,
                    c.block_end,
                    cfg.chunker_version_tag(),
                ),
            ).fetchone()[0]
        conn.execute(
            "DELETE FROM document_metadata WHERE arxiv_id = %s AND source <> 'manual'",
            (src.document_id,),
        )
        for m in doc.metadata:
            conn.execute(
                """INSERT INTO document_metadata (arxiv_id, field, source, value, confidence, note)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                (src.document_id, m.field, m.source, Jsonb(m.value), m.confidence, m.note),
            )
        record_warnings(conn, run_id, src.source_path, sha, doc.warnings)
    return {
        "pages": len(doc.pages),
        "sections": len(doc.sections),
        "blocks": len(doc.blocks),
        "chunks": len(doc.chunks),
    }


def set_manual_metadata(
    conn: psycopg.Connection, arxiv_id: str, field: str, value, note: str | None
) -> None:
    """Manual correction: stored as source 'manual', which wins in the resolved view."""
    with conn.transaction():
        conn.execute(
            """INSERT INTO document_metadata (arxiv_id, field, source, value, confidence, note)
               VALUES (%s, %s, 'manual', %s, 'verified', %s)
               ON CONFLICT (arxiv_id, field, source) DO UPDATE SET value = EXCLUDED.value,
                   note = EXCLUDED.note, recorded_at = now()""",
            (arxiv_id, field, Jsonb(value), note),
        )
