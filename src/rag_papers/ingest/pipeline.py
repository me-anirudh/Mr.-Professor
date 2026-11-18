"""Pipeline orchestration: incremental, parallel, retried, checkpointed, idempotent.

For each discovered file:
- unsupported / no_identifier / duplicate / unreadable  → recorded in source_files, skipped;
- already stored with the same parser + chunker version tags (and not --force) → 'unchanged';
- otherwise processed in a worker process (extract → classify → normalise → structure →
  chunk), then metadata + storage in the main process, one committed transaction per
  document (the connection is switched to autocommit, so each document is a durable
  checkpoint and an interrupted run resumes with the remaining files).
Workers take files from a bounded window, so one slow file never idles the others.
Transient failures are retried up to `max_attempts` with backoff; `ExtractionError`
(corrupt/encrypted/empty PDF) is permanent and recorded as 'failed' without retries.
"""

from __future__ import annotations

import os
import time
import traceback
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from rag_papers.db import migrate
from rag_papers.ingest import store
from rag_papers.ingest.config import IngestConfig
from rag_papers.ingest.discover import discover
from rag_papers.ingest.extract import ExtractionError
from rag_papers.ingest.metadata import extract_metadata, load_registry
from rag_papers.ingest.models import ExtractedDocument, IngestWarning, SourceFile

_COUNTER = None


def process_file(src: SourceFile, cfg: IngestConfig) -> ExtractedDocument:
    """All CPU-bound, DB-free stages for one file (runs in a worker process)."""
    global _COUNTER
    from rag_papers.ingest.chunk import TokenCounter, chunk_document
    from rag_papers.ingest.classify import classify_blocks
    from rag_papers.ingest.extract import extract_pdf
    from rag_papers.ingest.normalize import normalize_document
    from rag_papers.ingest.structure import build_structure

    if _COUNTER is None:
        _COUNTER = TokenCounter(cfg.chunk.tokenizer)
    doc = extract_pdf(src, cfg)
    cls = classify_blocks(doc)
    normalize_document(doc)
    build_structure(doc, cls["body_font_size"])
    chunk_document(doc, cfg.chunk, _COUNTER)
    return doc


def _init_worker(threads: int) -> None:
    from rag_papers.ingest.extract import limit_layout_threads

    limit_layout_threads(threads)


def _worker(args: tuple[SourceFile, IngestConfig]) -> tuple[SourceFile, object, int]:
    """Returns (src, ExtractedDocument | error string, attempts used)."""
    src, cfg = args
    for attempt in range(1, cfg.max_attempts + 1):
        try:
            return src, process_file(src, cfg), attempt
        except ExtractionError as exc:  # permanent: do not retry
            return src, f"ExtractionError: {exc}", attempt
        except Exception as exc:  # noqa: BLE001 - retried, then recorded
            if attempt == cfg.max_attempts:
                tb = traceback.format_exc(limit=3)
                return src, f"{type(exc).__name__}: {exc}\n{tb}", attempt
            time.sleep(min(2**attempt, 10))
    raise AssertionError("unreachable")


@dataclass
class RunResult:
    run_id: int
    counts: Counter = field(default_factory=Counter)
    failed: dict[str, str] = field(default_factory=dict)
    seconds: float = 0.0


def run_ingestion(
    conn: psycopg.Connection,
    dataset_dir: Path,
    cfg: IngestConfig,
    registry_cache: Path,
    only: set[str] | None = None,
    limit: int | None = None,
    force: bool = False,
    log=print,
) -> RunResult:
    t0 = time.perf_counter()
    # Autocommit, so a read never leaves an implicit transaction open: otherwise every
    # store_document transaction would only be a SAVEPOINT inside it and nothing would be
    # durable until the run ended. With autocommit each stored document is a checkpoint.
    if conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
        conn.commit()
    conn.autocommit = True
    migrate.apply(conn)
    files = discover(dataset_dir)
    if only:
        files = [f for f in files if f.document_id in only or f.source_path in only]
    run_id = store.start_run(
        conn, cfg, {"only": sorted(only) if only else None, "limit": limit, "force": force}
    )
    result = RunResult(run_id)
    todo: list[SourceFile] = []
    for f in files:
        if f.status != "discovered":
            store.record_source(conn, f, f.status, run_id, error=f.error)
            result.counts[f.status] += 1
            continue
        state = store.file_state(conn, f.sha256)
        if (
            state
            and not force
            and state["parser_version"] == cfg.parser_version_tag()
            and state["chunker_version"] == cfg.chunker_version_tag()
        ):
            store.record_source(conn, f, "unchanged", run_id)
            result.counts["unchanged"] += 1
            continue
        todo.append(f)
    if limit is not None:
        todo = todo[:limit]
    log(
        f"run {run_id}: {len(files)} files discovered, {len(todo)} to process, "
        f"{dict(result.counts)} skipped"
    )
    registry = (
        load_registry(sorted({f.document_id for f in todo}), registry_cache, cfg.offline_metadata)
        if todo
        else {}
    )
    workers = cfg.workers or min(8, os.cpu_count() or 1)
    try:
        threads = max(1, (os.cpu_count() or 1) // workers)
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=(threads,)
        ) as pool:
            # A bounded window of in-flight files keeps every worker busy (no waiting for the
            # slowest file of a batch) without queueing the whole corpus at once.
            pending = iter(todo)
            in_flight = set()
            done = 0

            def submit_next() -> None:
                f = next(pending, None)
                if f is not None:
                    in_flight.add(pool.submit(_worker, (f, cfg)))

            for _ in range(2 * workers):
                submit_next()
            while in_flight:
                finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in sorted(finished, key=lambda x: x.result()[0].source_path):
                    in_flight.discard(fut)
                    submit_next()
                    _handle_result(conn, run_id, *fut.result(), registry, cfg, result, log)
                    done += 1
                    if done % cfg.batch_size == 0 or done == len(todo):
                        log(
                            f"  checkpoint: {done}/{len(todo)} processed "
                            f"({result.counts['processed']} ok, {result.counts['failed']} failed)"
                        )
        status = "succeeded" if not result.counts["failed"] else "partial"
        result.seconds = round(time.perf_counter() - t0, 1)
        store.finish_run(
            conn,
            run_id,
            status,
            {**result.counts, "seconds": result.seconds, "failed": result.failed},
        )
    except BaseException as exc:
        conn.rollback()
        store.finish_run(conn, run_id, "failed", dict(result.counts), error=repr(exc)[:2000])
        raise
    return result


def _handle_result(conn, run_id, src, out, attempts, registry, cfg, result, log) -> None:
    if isinstance(out, str):
        store.record_source(conn, src, "failed", run_id, error=out[:4000], attempts=attempts)
        result.counts["failed"] += 1
        result.failed[src.source_path] = out.splitlines()[0]
        log(f"  FAILED {src.source_path}: {out.splitlines()[0]}")
        return
    doc: ExtractedDocument = out
    reg = registry.get(src.document_id)
    if reg is None:
        doc.warnings.append(
            IngestWarning(
                "metadata",
                "registry_missing",
                "no arXiv registry record; registry fields left empty",
            )
        )
    doc.metadata = extract_metadata(doc, reg)
    _store_with_retry(conn, run_id, doc, reg, cfg, attempts, result, log)


def _store_with_retry(conn, run_id, doc, reg, cfg, attempts, result, log) -> None:
    src = doc.source
    for attempt in range(1, cfg.max_attempts + 1):
        try:
            store.store_document(conn, run_id, doc, reg, cfg)
            store.record_source(conn, src, "processed", run_id, attempts=attempts)
            result.counts["processed"] += 1
            return
        except psycopg.OperationalError as exc:  # transient (connection) -> retry
            conn.rollback()
            if attempt == cfg.max_attempts:
                err = f"store failed after {attempt} attempts: {exc}"
                break
            time.sleep(min(2**attempt, 10))
        except Exception as exc:  # noqa: BLE001 - data error: record, keep going
            conn.rollback()
            err = f"store error: {type(exc).__name__}: {exc}"
            break
    store.record_source(conn, src, "failed", run_id, error=err[:4000], attempts=attempts)
    result.counts["failed"] += 1
    result.failed[src.source_path] = err
    log(f"  FAILED {src.source_path}: {err}")
