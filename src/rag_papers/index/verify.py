"""Storage validation, index health and measurements for an embedding set.

`check_storage` compares processing records with what is actually stored and returns a
list of checks, each {name, ok, value, detail}. Errors make `ok` false; informational
checks never fail. `measure_index` compares HNSW results with exact (sequential) cosine
search on sample query vectors (recall@k) and times both.
"""

from __future__ import annotations

import statistics
import time

import numpy as np
import psycopg

from rag_papers.index.indexer import coverage, index_name
from rag_papers.index.inputs import parse_vector


def _one(conn, sql: str, params=()) -> int:
    return conn.execute(sql, params).fetchone()[0]


def check_storage(conn: psycopg.Connection, set_id: int, norm_tolerance: float = 1e-3) -> dict:
    checks: list[dict] = []

    def add(name, value, ok=True, detail="", info=False):
        checks.append(
            {"name": name, "value": value, "ok": bool(ok) or info, "info": info, "detail": detail}
        )

    eset = conn.execute(
        "SELECT dimensions, normalized, status FROM embedding_sets WHERE id = %s", (set_id,)
    ).fetchone()
    if eset is None:
        raise ValueError(f"no embedding set {set_id}")
    dims, normalized, status = eset

    # Processing records vs stored documents.
    files_ok = _one(
        conn, "SELECT count(*) FROM source_files WHERE status IN ('processed', 'unchanged')"
    )
    files_failed = _one(conn, "SELECT count(*) FROM source_files WHERE status = 'failed'")
    active_docs = _one(conn, "SELECT count(*) FROM document_files WHERE is_active")
    add(
        "source files processed/unchanged vs active documents",
        f"{files_ok} / {active_docs}",
        files_ok == active_docs,
    )
    add("source files failed in Phase 3", files_failed, info=True)
    add(
        "documents without an active file",
        _one(
            conn,
            "SELECT count(*) FROM documents d WHERE NOT EXISTS (SELECT 1 FROM"
            " document_files f WHERE f.arxiv_id = d.arxiv_id AND f.is_active)",
        ),
        info=True,
    )

    cov = coverage(conn, set_id)
    add("eligible child chunks", cov["eligible"], cov["eligible"] > 0)
    add("embedded chunks", cov["embedded"], info=True)
    add(
        "missing vectors (eligible, not embedded, no failure recorded)",
        cov["missing"],
        cov["missing"] == 0,
    )
    add("failed chunks (recorded in embedding_failures)", cov["failed"], cov["failed"] == 0)

    add(
        "vectors whose length differs from the set's dimensions",
        _one(
            conn,
            "SELECT count(*) FROM chunk_embeddings WHERE embedding_set_id = %s"
            " AND vector_dims(embedding) <> %s",
            (set_id, dims),
        ),
        None,
    )
    checks[-1]["ok"] = checks[-1]["value"] == 0
    if normalized:
        bad = _one(
            conn,
            "SELECT count(*) FROM chunk_embeddings WHERE embedding_set_id = %s"
            " AND abs(vector_norm(embedding) - 1) > %s",
            (set_id, norm_tolerance),
        )
        add("vectors not unit-norm", bad, bad == 0)
    stale = _one(
        conn,
        "SELECT count(*) FROM chunk_embeddings e JOIN chunks c ON c.id = e.chunk_id"
        " WHERE e.embedding_set_id = %s AND (c.content_sha256 <> e.content_sha256"
        " OR c.file_sha256 <> e.file_sha256)",
        (set_id,),
    )
    add("vectors whose chunk text or file changed (stale)", stale, stale == 0)
    parents = _one(
        conn,
        "SELECT count(*) FROM chunk_embeddings e JOIN chunks c ON c.id = e.chunk_id"
        " WHERE e.embedding_set_id = %s AND c.chunk_type = 'parent'",
        (set_id,),
    )
    add("vectors attached to parent chunks", parents, parents == 0)
    add(
        "vectors of inactive (superseded) files",
        _one(
            conn,
            "SELECT count(*) FROM chunk_embeddings e JOIN document_files f"
            " ON f.sha256 = e.file_sha256 WHERE e.embedding_set_id = %s"
            " AND NOT f.is_active",
            (set_id,),
        ),
        info=True,
        detail="removed only by `prune --inactive-files`",
    )
    add(
        "cache rows not used by any chunk",
        _one(
            conn,
            "SELECT count(*) FROM embedding_cache c WHERE c.embedding_set_id = %s"
            " AND NOT EXISTS (SELECT 1 FROM chunk_embeddings e WHERE"
            " e.embedding_set_id = c.embedding_set_id AND e.input_sha256 = c.input_sha256)",
            (set_id,),
        ),
        info=True,
    )
    add(
        "cache rows missing for stored vectors",
        _one(
            conn,
            "SELECT count(*) FROM chunk_embeddings e WHERE e.embedding_set_id = %s"
            " AND NOT EXISTS (SELECT 1 FROM embedding_cache c WHERE"
            " c.embedding_set_id = e.embedding_set_id AND c.input_sha256 = e.input_sha256)",
            (set_id,),
        ),
        None,
    )
    checks[-1]["ok"] = checks[-1]["value"] == 0

    # Identifiers and relationships.
    add(
        "duplicate (file, ordinal) chunk keys",
        _one(
            conn,
            "SELECT count(*) FROM (SELECT 1 FROM chunks GROUP BY file_sha256, ordinal"
            " HAVING count(*) > 1) d",
        ),
        None,
    )
    checks[-1]["ok"] = checks[-1]["value"] == 0
    add(
        "chunks whose arxiv_id differs from their file's paper",
        _one(
            conn,
            "SELECT count(*) FROM chunks c JOIN document_files f"
            " ON f.sha256 = c.file_sha256 WHERE f.arxiv_id <> c.arxiv_id",
        ),
        None,
    )
    checks[-1]["ok"] = checks[-1]["value"] == 0
    orphan_children = _one(
        conn,
        "SELECT count(*) FROM chunks c WHERE c.chunk_type <> 'parent' AND ("
        " c.section_id IS NULL OR c.parent_chunk_id IS NULL OR NOT EXISTS (SELECT 1 FROM"
        " chunks p WHERE p.id = c.parent_chunk_id AND p.chunk_type = 'parent'"
        " AND p.file_sha256 = c.file_sha256))",
    )
    add(
        "child chunks without section or valid parent (orphaned)",
        orphan_children,
        orphan_children == 0,
    )
    bad_pages = _one(
        conn,
        "SELECT count(*) FROM chunks c JOIN document_files f ON f.sha256 = c.file_sha256"
        " WHERE c.page_start < 1 OR c.page_end < c.page_start OR c.page_end > f.page_count",
    )
    add(
        "chunks with page ranges outside their document (citation metadata)",
        bad_pages,
        bad_pages == 0,
    )
    no_title = _one(
        conn,
        "SELECT count(*) FROM document_files f WHERE f.is_active AND NOT EXISTS (SELECT 1"
        " FROM document_metadata_resolved m WHERE m.arxiv_id = f.arxiv_id AND m.field = 'title')",
    )
    add(
        "active papers without a resolved title",
        no_title,
        info=True,
        detail="embedded with the section path only",
    )

    # Index.
    idx = conn.execute(
        "SELECT i.indisvalid FROM pg_index i WHERE i.indexrelid = to_regclass(%s)",
        (index_name(set_id),),
    ).fetchone()
    add(
        f"HNSW index {index_name(set_id)}",
        "valid" if idx and idx[0] else "absent",
        bool(idx and idx[0]) or status == "building",
        info=status == "building",
    )
    ok = all(c["ok"] for c in checks)
    return {"set_id": set_id, "status": status, "ok": ok, "checks": checks}


def _sample_vectors(conn, set_id: int, n: int, seed: float = 0.42) -> list[tuple[int, np.ndarray]]:
    conn.execute("SELECT setseed(%s)", (seed,))
    rows = conn.execute(
        "SELECT chunk_id, embedding::text FROM chunk_embeddings WHERE embedding_set_id = %s"
        " ORDER BY random() LIMIT %s",
        (set_id, n),
    ).fetchall()
    return [(cid, parse_vector(v)) for cid, v in rows]


def _knn(conn, set_id: int, dims: int, vec_text: str, k: int) -> list[int]:
    # The ORDER BY expression and WHERE clause match the partial index definition exactly.
    sql = (
        f"SELECT chunk_id FROM chunk_embeddings WHERE embedding_set_id = {int(set_id)}"  # noqa: S608
        f" ORDER BY embedding::vector({int(dims)}) <=> %s::vector({int(dims)}) LIMIT %s"
    )
    return [r[0] for r in conn.execute(sql, (vec_text, k)).fetchall()]


def measure_index(
    conn: psycopg.Connection,
    set_id: int,
    queries: int = 200,
    k: int = 10,
    ef_search_values: tuple[int, ...] = (40, 100, 200),
) -> dict:
    """HNSW recall@k against exact search and latency, on stored vectors as queries.

    Query vectors are stored chunk vectors (each should find itself first); real query
    encodings are measured separately (`measure_query_encoding`)."""
    dims = conn.execute(
        "SELECT dimensions FROM embedding_sets WHERE id = %s", (set_id,)
    ).fetchone()[0]
    sample = _sample_vectors(conn, set_id, queries)
    texts = [(cid, "[" + ",".join(repr(x) for x in v.tolist()) + "]") for cid, v in sample]
    out: dict = {"queries": len(sample), "k": k}
    with conn.transaction():
        conn.execute("SET LOCAL enable_indexscan = off")
        conn.execute("SET LOCAL enable_bitmapscan = off")
        exact, t_exact = [], []
        for _, t in texts:
            t0 = time.perf_counter()
            exact.append(_knn(conn, set_id, dims, t, k))
            t_exact.append((time.perf_counter() - t0) * 1000)
    out["exact_ms_p50"] = round(statistics.median(t_exact), 2)
    out["exact_ms_p95"] = round(float(np.percentile(t_exact, 95)), 2)
    out["hnsw"] = {}
    for ef in ef_search_values:
        with conn.transaction():
            conn.execute(f"SET LOCAL hnsw.ef_search = {int(ef)}")
            plan = "\n".join(
                r[0]
                for r in conn.execute(
                    f"EXPLAIN SELECT chunk_id FROM chunk_embeddings"  # noqa: S608
                    f" WHERE embedding_set_id = {int(set_id)}"
                    f" ORDER BY embedding::vector({int(dims)}) <=> %s::vector({int(dims)})"
                    f" LIMIT %s",
                    (texts[0][1], k),
                ).fetchall()
            )
            got, times = [], []
            for _, t in texts:
                t0 = time.perf_counter()
                got.append(_knn(conn, set_id, dims, t, k))
                times.append((time.perf_counter() - t0) * 1000)
        recall = statistics.mean(len(set(g) & set(e)) / k for g, e in zip(got, exact, strict=True))
        self_first = statistics.mean(
            1.0 if g and g[0] == cid else 0.0 for g, (cid, _) in zip(got, texts, strict=True)
        )
        out["hnsw"][ef] = {
            "recall_at_k": round(recall, 4),
            "self_is_first": round(self_first, 4),
            "ms_p50": round(statistics.median(times), 2),
            "ms_p95": round(float(np.percentile(times, 95)), 2),
            "uses_index": index_name(set_id) in plan,
        }
    return out


def measure_query_encoding(embedder, instruction: str, questions: list[str]) -> dict:
    embedder.embed([instruction + questions[0]])  # warm-up
    times = []
    for q in questions:
        t0 = time.perf_counter()
        embedder.embed([instruction + q])
        times.append((time.perf_counter() - t0) * 1000)
    return {
        "queries": len(questions),
        "ms_p50": round(statistics.median(times), 2),
        "ms_p95": round(float(np.percentile(times, 95)), 2),
    }


def storage_sizes(conn) -> dict:
    rows = conn.execute(
        "SELECT c.relname, pg_total_relation_size(c.oid) FROM pg_class c"
        " WHERE c.relname IN ('chunk_embeddings', 'embedding_cache')"
        " OR c.relname LIKE 'chunk_embeddings_hnsw_s%%'"
    ).fetchall()
    return {name: round(size / 1e6, 1) for name, size in rows}
