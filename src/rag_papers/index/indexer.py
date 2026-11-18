"""Incremental, resumable embedding into versioned embedding sets.

`embed_chunks` embeds every *eligible* chunk that has no vector in the set yet:
- eligible = a child chunk (not 'parent') of an active document file whose stored text is
  non-empty and matches its content hash (`inputs.check_chunk`), and whose model input fits
  `max_input_tokens` (never silently truncated);
- unchanged inputs are restored from `embedding_cache` (content-addressed), so Phase 3
  reprocessing or re-running is cheap and never recomputes a vector;
- the rest are embedded in length-sorted batches; each batch's vectors are validated and
  stored in one transaction (a checkpoint): an interrupted run loses at most one batch and
  the next run continues with the remaining chunks;
- transient model errors and rate limits are retried with backoff; a batch that still
  fails is retried one input at a time, so one bad input cannot sink its batch;
- failures are recorded per chunk in `embedding_failures` and cleared on success.

`finalize_set` builds the set's partial HNSW index and validates the set; `activate_set`
makes a validated set the one retrieval uses, retiring the previous one in the same
transaction (the old set's vectors and index stay until explicitly pruned).
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

import psycopg
from psycopg.types.json import Jsonb

from rag_papers.index.config import EmbeddingConfig
from rag_papers.index.embedder import Embedder, ModelMismatchError, RateLimitError
from rag_papers.index.embedder import TransientEmbeddingError as Transient
from rag_papers.index.inputs import build_input, check_chunk, check_vectors, sha256, vector_literal

DETERMINISTIC_FAILURES = ("invalid_input", "too_long")  # retrying cannot change the outcome
RESTORE_BATCH = 1000


class SetStateError(RuntimeError):
    pass


@dataclass
class IndexResult:
    run_id: int
    set_id: int
    counts: Counter = field(default_factory=Counter)
    seconds: float = 0.0
    embed_seconds: float = 0.0
    store_seconds: float = 0.0


def index_name(set_id: int) -> str:
    return f"chunk_embeddings_hnsw_s{set_id}"


def _autocommit(conn: psycopg.Connection) -> None:
    if conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
        conn.commit()
    conn.autocommit = True


def ensure_set(conn: psycopg.Connection, cfg: EmbeddingConfig) -> dict:
    """The embedding set for this configuration, created ('building') if new."""
    row = conn.execute(
        "SELECT id, status, dimensions FROM embedding_sets WHERE config_hash = %s",
        (cfg.config_hash(),),
    ).fetchone()
    if row is None:
        row = conn.execute(
            "INSERT INTO embedding_sets (model_name, model_revision, dimensions, distance,"
            " normalized, max_input_tokens, input_template, query_instruction, config,"
            " config_hash) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
            " RETURNING id, status, dimensions",
            (
                cfg.model_name,
                cfg.model_revision,
                cfg.dimensions,
                cfg.distance,
                cfg.normalized,
                cfg.max_input_tokens,
                cfg.input_template,
                cfg.query_instruction,
                Jsonb(cfg.identity()),
                cfg.config_hash(),
            ),
        ).fetchone()
    return {"id": row[0], "status": row[1], "dimensions": row[2]}


def _check_embedder(embedder: Embedder, cfg: EmbeddingConfig) -> None:
    if (embedder.name, embedder.revision) != (cfg.model_name, cfg.model_revision):
        raise ModelMismatchError(
            f"embedder is {embedder.name}@{embedder.revision}, "
            f"config is {cfg.model_name}@{cfg.model_revision}"
        )
    if embedder.dimensions != cfg.dimensions:
        raise ModelMismatchError(
            f"embedder has {embedder.dimensions} dimensions, set expects {cfg.dimensions}"
        )


def _candidates(conn, set_id: int, only: set[str] | None, retry_failed: bool) -> list[tuple]:
    sql = (
        "SELECT c.id, c.arxiv_id, c.file_sha256, c.section_path, c.text, c.content_sha256,"
        " c.token_count, coalesce(c.chunker_version, f.chunker_version)"
        " FROM chunks c JOIN document_files f ON f.sha256 = c.file_sha256 AND f.is_active"
        " WHERE c.chunk_type <> 'parent'"
        " AND NOT EXISTS (SELECT 1 FROM chunk_embeddings e"
        "   WHERE e.chunk_id = c.id AND e.embedding_set_id = %(set)s)"
    )
    if not retry_failed:
        sql += (
            " AND NOT EXISTS (SELECT 1 FROM embedding_failures x WHERE x.chunk_id = c.id"
            "   AND x.embedding_set_id = %(set)s AND x.reason = ANY(%(det)s))"
        )
    if only:
        sql += " AND c.arxiv_id = ANY(%(only)s)"
    sql += " ORDER BY c.id"
    return conn.execute(
        sql, {"set": set_id, "only": sorted(only or []), "det": list(DETERMINISTIC_FAILURES)}
    ).fetchall()


def _titles(conn) -> dict[str, str]:
    return dict(
        conn.execute(
            "SELECT arxiv_id, value #>> '{}' FROM document_metadata_resolved WHERE field = 'title'"
        ).fetchall()
    )


def _record_failures(conn, set_id: int, run_id: int, items: list[tuple[int, str, str]]) -> None:
    if not items:
        return
    with conn.transaction():
        conn.cursor().executemany(
            "INSERT INTO embedding_failures (embedding_set_id, chunk_id, run_id, reason, detail)"
            " VALUES (%s, %s, %s, %s, %s)"
            " ON CONFLICT (embedding_set_id, chunk_id) DO UPDATE SET run_id = EXCLUDED.run_id,"
            " reason = EXCLUDED.reason, detail = EXCLUDED.detail,"
            " attempts = embedding_failures.attempts + 1, updated_at = now()",
            [(set_id, cid, run_id, reason, detail[:2000]) for cid, reason, detail in items],
        )


def _restore_from_cache(conn, set_id: int, dims: int, work: list[dict]) -> set[int]:
    """Insert rows for inputs already in the cache; returns the restored chunk ids."""
    restored: set[int] = set()
    for i in range(0, len(work), RESTORE_BATCH):
        part = work[i : i + RESTORE_BATCH]
        with conn.transaction():
            rows = conn.execute(
                "INSERT INTO chunk_embeddings (chunk_id, embedding_set_id, dimensions,"
                " file_sha256, chunker_version, content_sha256, input_sha256, input_tokens,"
                " embedding)"
                " SELECT u.chunk_id, %s, %s, u.file_sha, u.chunker, u.content_sha, u.input_sha,"
                "        u.tokens, ec.embedding"
                " FROM unnest(%s::bigint[], %s::text[], %s::text[], %s::text[], %s::text[],"
                "             %s::int[]) AS u(chunk_id, file_sha, chunker, content_sha,"
                "             input_sha, tokens)"
                " JOIN embedding_cache ec ON ec.embedding_set_id = %s"
                "  AND ec.input_sha256 = u.input_sha"
                " ON CONFLICT DO NOTHING RETURNING chunk_id",
                (
                    set_id,
                    dims,
                    [w["id"] for w in part],
                    [w["file_sha"] for w in part],
                    [w["chunker"] for w in part],
                    [w["content_sha"] for w in part],
                    [w["input_sha"] for w in part],
                    [w["tokens"] for w in part],
                    set_id,
                ),
            ).fetchall()
            ids = [r[0] for r in rows]
            if ids:
                conn.execute(
                    "DELETE FROM embedding_failures WHERE embedding_set_id = %s"
                    " AND chunk_id = ANY(%s)",
                    (set_id, ids),
                )
        restored.update(ids)
    return restored


def _embed_with_retry(embedder: Embedder, texts: list[str], cfg: EmbeddingConfig, log):
    for attempt in range(1, cfg.max_attempts + 1):
        try:
            return embedder.embed(texts)
        except RateLimitError as exc:
            if attempt == cfg.max_attempts:
                raise
            wait = exc.retry_after or cfg.retry_base_seconds * 2 ** (attempt - 1)
            log(f"  rate limited; retrying in {wait:.1f}s")
            time.sleep(wait)
        except Transient:
            if attempt == cfg.max_attempts:
                raise
            time.sleep(cfg.retry_base_seconds * 2 ** (attempt - 1))
    raise AssertionError("unreachable")


def _embed_batch(embedder, batch: list[dict], cfg: EmbeddingConfig, log):
    """Vectors for a batch: list aligned with batch, each an array or an error string."""
    texts = [w["input"] for w in batch]
    try:
        vecs = _embed_with_retry(embedder, texts, cfg, log)
        problems = check_vectors(
            vecs, len(batch), cfg.dimensions, cfg.normalized, cfg.norm_tolerance
        )
        if not any(p and p.startswith("batch shape") for p in problems):
            return [("invalid_vector", p) if p else v for v, p in zip(vecs, problems, strict=True)]
    except ModelMismatchError:
        raise
    except Exception as exc:  # noqa: BLE001 - isolate the failing input below
        if len(batch) == 1:
            return [("model_error", f"{type(exc).__name__}: {exc}")]
    if len(batch) == 1:  # wrong shape for a single input
        return [("invalid_vector", "model returned a wrongly shaped vector")]
    out = []
    for w in batch:  # one at a time, so one bad input cannot fail the whole batch
        out += _embed_batch(embedder, [w], cfg, log)
    return out


def _store_batch(conn, set_id: int, dims: int, rows: list[tuple[dict, object]], attempts: int):
    for attempt in range(1, attempts + 1):
        try:
            with conn.transaction():
                cur = conn.cursor()
                unique = {w["input_sha"]: v for w, v in rows}
                # ON CONFLICT: another run (or an earlier batch) may have cached the input.
                cur.executemany(
                    "INSERT INTO embedding_cache (embedding_set_id, dimensions, input_sha256,"
                    " embedding) VALUES (%s, %s, %s, %s::vector) ON CONFLICT DO NOTHING",
                    [(set_id, dims, h, vector_literal(v)) for h, v in unique.items()],
                )
                # Chunk rows are new by construction (candidates have no row in the set).
                with cur.copy(
                    "COPY chunk_embeddings (chunk_id, embedding_set_id, dimensions, file_sha256,"
                    " chunker_version, content_sha256, input_sha256, input_tokens, embedding)"
                    " FROM STDIN"
                ) as cp:
                    for w, v in rows:
                        cp.write_row(
                            (
                                w["id"],
                                set_id,
                                dims,
                                w["file_sha"],
                                w["chunker"],
                                w["content_sha"],
                                w["input_sha"],
                                w["tokens"],
                                vector_literal(v),
                            )
                        )
                conn.execute(
                    "DELETE FROM embedding_failures WHERE embedding_set_id = %s"
                    " AND chunk_id = ANY(%s)",
                    (set_id, [w["id"] for w, _ in rows]),
                )
            return
        except psycopg.OperationalError:
            if attempt == attempts or conn.closed or conn.broken:
                raise
            time.sleep(min(2**attempt, 10))


def embed_chunks(
    conn: psycopg.Connection,
    embedder: Embedder,
    cfg: EmbeddingConfig,
    only: set[str] | None = None,
    limit: int | None = None,
    retry_failed: bool = False,
    log=print,
) -> IndexResult:
    _autocommit(conn)
    _check_embedder(embedder, cfg)
    t0 = time.perf_counter()
    eset = ensure_set(conn, cfg)
    if eset["status"] == "retired":
        raise SetStateError(f"embedding set {eset['id']} is retired; reactivate it explicitly")
    set_id, dims = eset["id"], eset["dimensions"]
    run_id = conn.execute(
        "INSERT INTO embedding_runs (embedding_set_id, args) VALUES (%s, %s) RETURNING id",
        (set_id, Jsonb({"only": sorted(only) if only else None, "limit": limit})),
    ).fetchone()[0]
    res = IndexResult(run_id, set_id)
    try:
        rows = _candidates(conn, set_id, only, retry_failed)
        if limit is not None:
            rows = rows[:limit]
        titles = _titles(conn)
        work, invalid = [], []
        for cid, aid, file_sha, path, text, content_sha, tokens, chunker in rows:
            problem = check_chunk(text, content_sha, tokens)
            if problem:
                invalid.append((cid, "invalid_input", problem))
                continue
            model_input = build_input(titles.get(aid), path, text)
            work.append(
                {
                    "id": cid,
                    "file_sha": file_sha,
                    "chunker": chunker or "unknown",
                    "content_sha": content_sha,
                    "input": model_input,
                    "input_sha": sha256(model_input),
                }
            )
        counts = embedder.count_tokens([w["input"] for w in work]) if work else []
        for w, n in zip(work, counts, strict=True):
            w["tokens"] = n
        too_long = [w for w in work if w["tokens"] > cfg.max_input_tokens]
        invalid += [
            (w["id"], "too_long", f"{w['tokens']} tokens > {cfg.max_input_tokens}")
            for w in too_long
        ]
        work = [w for w in work if w["tokens"] <= cfg.max_input_tokens]
        _record_failures(conn, set_id, run_id, invalid)
        res.counts["candidates"] = len(rows)
        res.counts["invalid_input"] = sum(1 for i in invalid if i[1] == "invalid_input")
        res.counts["too_long"] = len(too_long)

        restored = _restore_from_cache(conn, set_id, dims, work)
        res.counts["restored_from_cache"] = len(restored)
        todo_all = [w for w in work if w["id"] not in restored]
        # Identical inputs (e.g. repeated boilerplate chunks) are embedded once and the vector
        # is attached to every chunk that shares it.
        sharing: dict[str, list[dict]] = {}
        for w in todo_all:
            sharing.setdefault(w["input_sha"], []).append(w)
        todo = sorted((ws[0] for ws in sharing.values()), key=lambda w: w["tokens"])
        res.counts["duplicate_inputs"] = len(todo_all) - len(todo)
        log(
            f"embedding run {run_id} (set {set_id}): {len(rows)} candidates, "
            f"{len(restored)} restored from cache, {len(todo)} distinct inputs to embed for "
            f"{len(todo_all)} chunks, {len(invalid)} invalid"
        )
        done, last_log = 0, time.perf_counter()
        for i in range(0, len(todo), cfg.batch_size):
            batch = todo[i : i + cfg.batch_size]
            te = time.perf_counter()
            results = _embed_batch(embedder, batch, cfg, log)
            res.embed_seconds += time.perf_counter() - te
            ok = [
                (shared, r)
                for w, r in zip(batch, results, strict=True)
                if not isinstance(r, tuple)
                for shared in sharing[w["input_sha"]]
            ]
            bad = [
                (shared["id"], r[0], r[1])
                for w, r in zip(batch, results, strict=True)
                if isinstance(r, tuple)
                for shared in sharing[w["input_sha"]]
            ]
            ts = time.perf_counter()
            if ok:
                _store_batch(conn, set_id, dims, ok, cfg.max_attempts)
            _record_failures(conn, set_id, run_id, bad)
            res.store_seconds += time.perf_counter() - ts
            res.counts["embedded"] += len(ok)
            for _, reason, _d in bad:
                res.counts[reason] += 1
            done += len(batch)
            if time.perf_counter() - last_log > 30 or done == len(todo):
                rate = done / max(res.embed_seconds, 1e-9)
                eta = (len(todo) - done) / rate if rate else 0
                log(f"  {done}/{len(todo)} embedded ({rate:.1f}/s, ETA {eta / 60:.1f} min)")
                last_log = time.perf_counter()
        failed = sum(
            res.counts[k] for k in ("invalid_input", "too_long", "model_error", "invalid_vector")
        )
        res.seconds = round(time.perf_counter() - t0, 1)
        stats = {
            **res.counts,
            "seconds": res.seconds,
            "embed_seconds": round(res.embed_seconds, 1),
            "store_seconds": round(res.store_seconds, 1),
        }
        conn.execute(
            "UPDATE embedding_runs SET finished_at = now(), status = %s, stats = %s WHERE id = %s",
            ("partial" if failed else "succeeded", Jsonb(stats), run_id),
        )
    except BaseException as exc:
        conn.execute(
            "UPDATE embedding_runs SET finished_at = now(), status = 'failed', stats = %s,"
            " error = %s WHERE id = %s",
            (Jsonb(dict(res.counts)), repr(exc)[:2000], run_id),
        )
        raise
    return res


def coverage(conn, set_id: int) -> dict:
    """Eligible child chunks of active files vs. vectors and recorded failures in the set."""
    row = conn.execute(
        "SELECT count(*),"
        " count(*) FILTER (WHERE e.chunk_id IS NOT NULL),"
        " count(*) FILTER (WHERE e.chunk_id IS NULL AND x.chunk_id IS NOT NULL),"
        " count(*) FILTER (WHERE e.chunk_id IS NULL AND x.chunk_id IS NULL)"
        " FROM chunks c JOIN document_files f ON f.sha256 = c.file_sha256 AND f.is_active"
        " LEFT JOIN chunk_embeddings e ON e.chunk_id = c.id AND e.embedding_set_id = %s"
        " LEFT JOIN embedding_failures x ON x.chunk_id = c.id AND x.embedding_set_id = %s"
        " WHERE c.chunk_type <> 'parent'",
        (set_id, set_id),
    ).fetchone()
    return dict(zip(("eligible", "embedded", "failed", "missing"), row, strict=True))


def build_index(conn, set_id: int, cfg: EmbeddingConfig, log=print) -> float | None:
    """Create the set's partial HNSW index if absent; returns build seconds (None = existed)."""
    _autocommit(conn)
    name = index_name(set_id)
    if conn.execute("SELECT to_regclass(%s)", (name,)).fetchone()[0]:
        return None
    dims = conn.execute("SELECT dimensions FROM embedding_sets WHERE id = %s", (set_id,)).fetchone()
    t0 = time.perf_counter()
    # Identifiers and numbers below come from the database / typed config, never user text.
    conn.execute(
        f"CREATE INDEX {name} ON chunk_embeddings USING hnsw"
        f" ((embedding::vector({int(dims[0])})) vector_cosine_ops)"
        f" WITH (m = {int(cfg.hnsw_m)}, ef_construction = {int(cfg.hnsw_ef_construction)})"
        f" WHERE embedding_set_id = {int(set_id)}"
    )
    conn.execute("ANALYZE chunk_embeddings")
    seconds = round(time.perf_counter() - t0, 2)
    log(f"built {name} in {seconds}s")
    return seconds


def finalize_set(conn, set_id: int, cfg: EmbeddingConfig, checks: dict, log=print) -> dict:
    """Build the index and mark the set 'ready' if the storage checks passed."""
    seconds = build_index(conn, set_id, cfg, log)
    status = conn.execute("SELECT status FROM embedding_sets WHERE id = %s", (set_id,)).fetchone()[
        0
    ]
    stats = {"coverage": coverage(conn, set_id), "checks_ok": checks["ok"]}
    if seconds is not None:
        stats["index_build_seconds"] = seconds
    if checks["ok"] and status == "building":
        status = "ready"
    conn.execute(
        "UPDATE embedding_sets SET status = %s, validated_at = CASE WHEN %s THEN now()"
        " ELSE validated_at END, stats = stats || %s WHERE id = %s",
        (status, checks["ok"], Jsonb(stats), set_id),
    )
    return {"status": status, **stats}


def activate_set(conn, set_id: int) -> None:
    """Make a validated set the active one; the previous active set is retired (kept)."""
    _autocommit(conn)
    with conn.transaction():
        row = conn.execute(
            "SELECT status, validated_at FROM embedding_sets WHERE id = %s FOR UPDATE", (set_id,)
        ).fetchone()
        if row is None:
            raise SetStateError(f"no embedding set {set_id}")
        if row[0] == "active":
            return
        if row[0] not in ("ready", "retired") or row[1] is None:
            raise SetStateError(f"set {set_id} is '{row[0]}' and not validated; run verify first")
        if not conn.execute("SELECT to_regclass(%s)", (index_name(set_id),)).fetchone()[0]:
            raise SetStateError(f"set {set_id} has no HNSW index")
        conn.execute(
            "UPDATE embedding_sets SET status = 'retired', retired_at = now()"
            " WHERE status = 'active'"
        )
        conn.execute(
            "UPDATE embedding_sets SET status = 'active', activated_at = now() WHERE id = %s",
            (set_id,),
        )


def prune(
    conn,
    inactive_files: bool = False,
    orphan_cache: bool = False,
    retired_sets: bool = False,
    dry_run: bool = True,
) -> dict:
    """Remove obsolete vectors, only the categories requested. Dry run by default."""
    _autocommit(conn)
    out = {}
    with conn.transaction():
        if inactive_files:
            out["inactive_file_embeddings"] = conn.execute(
                "SELECT count(*) FROM chunk_embeddings e JOIN document_files f"
                " ON f.sha256 = e.file_sha256 WHERE NOT f.is_active"
            ).fetchone()[0]
            if not dry_run:
                conn.execute(
                    "DELETE FROM chunk_embeddings e USING document_files f"
                    " WHERE f.sha256 = e.file_sha256 AND NOT f.is_active"
                )
        if orphan_cache:
            orphan = (
                " FROM embedding_cache c WHERE NOT EXISTS (SELECT 1 FROM chunk_embeddings e"
                " WHERE e.embedding_set_id = c.embedding_set_id"
                " AND e.input_sha256 = c.input_sha256)"
            )
            out["orphan_cache_rows"] = conn.execute("SELECT count(*)" + orphan).fetchone()[0]
            if not dry_run:
                conn.execute(
                    "DELETE FROM embedding_cache c WHERE NOT EXISTS (SELECT 1 FROM"
                    " chunk_embeddings e WHERE e.embedding_set_id = c.embedding_set_id"
                    " AND e.input_sha256 = c.input_sha256)"
                )
        if retired_sets:
            ids = [
                r[0] for r in conn.execute("SELECT id FROM embedding_sets WHERE status = 'retired'")
            ]
            out["retired_sets"] = ids
            if not dry_run:
                for i in ids:
                    conn.execute(f"DROP INDEX IF EXISTS {index_name(int(i))}")
                conn.execute("DELETE FROM embedding_sets WHERE status = 'retired'")
    out["dry_run"] = dry_run
    return out
