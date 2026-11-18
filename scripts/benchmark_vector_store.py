"""Phase 4 vector-store benchmark on the stored corpus (read-only on the database).

Measures, for the active embedding set:
- real question encoding latency (bge-small with its query instruction);
- end-to-end dense nearest-neighbour latency (encode + HNSW) at several ef_search values;
- metadata filtering with HNSW: pgvector 0.6 filters *after* the index scan (no iterative
  scans), so a filtered query can return fewer than k rows. Compared with exact search;
- embedding throughput / memory on a sample, and stored insert timing from the run log.

Writes docs/experiments/VECTOR_INDEX_BENCHMARK.md and .json.

    HF_HUB_OFFLINE=1 python scripts/benchmark_vector_store.py
"""

from __future__ import annotations

import json
import random
import statistics
import time

import numpy as np
import psutil

from rag_papers.config import REPO_ROOT, load_service_settings
from rag_papers.db.connection import connect
from rag_papers.index.config import EmbeddingConfig
from rag_papers.index.embedder import SentenceTransformerEmbedder
from rag_papers.index.inputs import build_input, vector_literal
from rag_papers.index.verify import measure_index, storage_sizes

QUESTIONS = [
    "How do policies exploit flaws in learned reward models?",
    "What is deceptive alignment and how can it be detected?",
    "Which methods are used to red-team large language models?",
    "How does RLHF compare with direct preference optimization?",
    "What evidence is there that models fake alignment during training?",
    "How can chain-of-thought monitoring detect misbehaviour?",
    "What are the risks of in-context scheming by frontier models?",
    "How is scalable oversight evaluated with weak supervisors?",
    "Which jailbreak attacks transfer across models?",
    "What does constitutional AI train the model to do?",
    "How are safety constraints enforced in reinforcement learning?",
    "What is sycophancy in language models?",
    "How do sparse autoencoders help interpretability?",
    "What governance measures are proposed for frontier AI?",
    "How faithful are chain-of-thought explanations?",
    "What benchmarks measure dangerous capabilities?",
    "How can backdoors be inserted into language models?",
    "What is the role of the reward model in reward hacking?",
    "How does model size affect deception?",
    "What are concrete problems in AI safety?",
]
EXCLUDED_TYPES = ("reference", "appendix", "template")
OUT = REPO_ROOT / "docs" / "experiments"


def pct(v, p):
    return round(float(np.percentile(v, p)), 2)


def main() -> None:
    cfg = EmbeddingConfig()
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    t0 = time.perf_counter()
    emb = SentenceTransformerEmbedder(cfg)
    load_s = time.perf_counter() - t0
    rss_model = proc.memory_info().rss
    res: dict = {
        "model_load_seconds": round(load_s, 2),
        "rss_mb_model_loaded": round((rss_model - rss0) / 1e6),
    }
    with connect(load_service_settings().database_url) as conn:
        conn.autocommit = True
        sid, dims = conn.execute(
            "SELECT id, dimensions FROM embedding_sets WHERE status = 'active'"
        ).fetchone()
        res["set_id"] = sid

        # Query encoding.
        emb.embed([cfg.query_instruction + QUESTIONS[0]])
        enc_ms, qvecs = [], []
        for q in QUESTIONS:
            t = time.perf_counter()
            qvecs.append(emb.embed([cfg.query_instruction + q])[0])
            enc_ms.append((time.perf_counter() - t) * 1000)
        res["query_encoding_ms"] = {"p50": pct(enc_ms, 50), "p95": pct(enc_ms, 95)}

        knn = (
            f"SELECT chunk_id FROM chunk_embeddings WHERE embedding_set_id = {int(sid)}"  # noqa: S608
            f" ORDER BY embedding::vector({int(dims)}) <=> %s::vector({int(dims)}) LIMIT %s"
        )
        filtered = (
            f"SELECT e.chunk_id FROM chunk_embeddings e JOIN chunks c ON c.id = e.chunk_id"  # noqa: S608
            f" WHERE e.embedding_set_id = {int(sid)} AND c.chunk_type <> ALL(%s)"
            f" ORDER BY e.embedding::vector({int(dims)}) <=> %s::vector({int(dims)}) LIMIT %s"
        )
        per_paper = (
            f"SELECT e.chunk_id FROM chunk_embeddings e JOIN chunks c ON c.id = e.chunk_id"  # noqa: S608
            f" WHERE e.embedding_set_id = {int(sid)} AND c.arxiv_id = %s"
            f" ORDER BY e.embedding::vector({int(dims)}) <=> %s::vector({int(dims)}) LIMIT %s"
        )
        lits = [vector_literal(v) for v in qvecs]
        papers = [r[0] for r in conn.execute("SELECT arxiv_id FROM documents ORDER BY 1")]
        random.seed(0)
        sample_papers = random.sample(papers, len(lits))

        def run(sql_fn, ef=None, exact=False):
            rows, times = [], []
            with conn.transaction():
                if exact:
                    conn.execute("SET LOCAL enable_indexscan = off")
                    conn.execute("SET LOCAL enable_bitmapscan = off")
                if ef:
                    conn.execute(f"SET LOCAL hnsw.ef_search = {int(ef)}")
                for i, lit in enumerate(lits):
                    sql, params = sql_fn(i, lit)
                    t = time.perf_counter()
                    rows.append([r[0] for r in conn.execute(sql, params).fetchall()])
                    times.append((time.perf_counter() - t) * 1000)
            return rows, times

        k = 10
        exact_rows, exact_t = run(lambda i, lit: (knn, (lit, k)), exact=True)
        ex_f, ex_f_t = run(lambda i, lit: (filtered, (list(EXCLUDED_TYPES), lit, k)), exact=True)
        ex_p, ex_p_t = run(lambda i, lit: (per_paper, (sample_papers[i], lit, k)), exact=True)
        res["exact_ms"] = {
            "unfiltered_p50": pct(exact_t, 50),
            "type_filter_p50": pct(ex_f_t, 50),
            "per_paper_p50": pct(ex_p_t, 50),
        }
        res["hnsw"] = {}
        for ef in (40, 100, 200):
            r_u, t_u = run(lambda i, lit: (knn, (lit, k)), ef=ef)
            r_f, t_f = run(lambda i, lit: (filtered, (list(EXCLUDED_TYPES), lit, k)), ef=ef)
            r_p, t_p = run(lambda i, lit: (per_paper, (sample_papers[i], lit, k)), ef=ef)

            def recall(got, exp):
                return round(
                    statistics.mean(
                        len(set(g) & set(e)) / max(len(e), 1) for g, e in zip(got, exp, strict=True)
                    ),
                    4,
                )

            res["hnsw"][ef] = {
                "unfiltered": {
                    "recall_at_10": recall(r_u, exact_rows),
                    "ms_p50": pct(t_u, 50),
                    "ms_p95": pct(t_u, 95),
                    "end_to_end_ms_p50": round(pct(t_u, 50) + res["query_encoding_ms"]["p50"], 2),
                },
                "type_filter": {
                    "recall_at_10": recall(r_f, ex_f),
                    "ms_p50": pct(t_f, 50),
                    "mean_rows_returned": statistics.mean(map(len, r_f)),
                },
                "per_paper_filter": {
                    "recall_at_10": recall(r_p, ex_p),
                    "ms_p50": pct(t_p, 50),
                    "mean_rows_returned": statistics.mean(map(len, r_p)),
                    "exact_mean_rows": statistics.mean(map(len, ex_p)),
                },
            }
        res["stored_vector_self_check"] = measure_index(
            conn, sid, queries=300, k=10, ef_search_values=(40, 100)
        )
        res["sizes_mb"] = storage_sizes(conn)
        run_row = conn.execute(
            "SELECT stats FROM embedding_runs WHERE status = 'succeeded'"
            " AND (stats->>'embedded')::int > 1000 ORDER BY id LIMIT 1"
        ).fetchone()
        if run_row:
            s = run_row[0]
            res["full_run"] = {
                "chunks_embedded": s["embedded"],
                "seconds": s["seconds"],
                "embed_seconds": s["embed_seconds"],
                "store_seconds": s["store_seconds"],
                "embed_chunks_per_s": round(s["embedded"] / s["embed_seconds"], 1),
                "store_rows_per_s": round(s["embedded"] / s["store_seconds"], 1),
            }
        # Throughput / memory on a sample of real inputs.
        rows = conn.execute(
            "SELECT c.section_path, c.text, m.value #>> '{}' FROM chunks c"
            " JOIN document_files f ON f.sha256 = c.file_sha256 AND f.is_active"
            " LEFT JOIN document_metadata_resolved m ON m.arxiv_id = c.arxiv_id"
            " AND m.field = 'title' WHERE c.chunk_type <> 'parent' ORDER BY c.id"
        ).fetchall()
    sample = [build_input(t, p, x) for p, x, t in random.sample(rows, 512)]
    sample.sort(key=len)
    peak = proc.memory_info().rss
    for bs in (16, 32):
        emb.batch_size = bs
        t = time.perf_counter()
        emb.embed(sample)
        dt = time.perf_counter() - t
        peak = max(peak, proc.memory_info().rss)
        res[f"sample_512_batch_{bs}_chunks_per_s"] = round(512 / dt, 1)
    res["rss_mb_peak"] = round(peak / 1e6)
    battery = psutil.sensors_battery()
    res["power"] = "battery" if battery and not battery.power_plugged else "mains"
    res["cpu_freq_mhz"] = round(psutil.cpu_freq().current) if psutil.cpu_freq() else None
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "vector_index_benchmark.json").write_text(json.dumps(res, indent=1) + "\n", "utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
