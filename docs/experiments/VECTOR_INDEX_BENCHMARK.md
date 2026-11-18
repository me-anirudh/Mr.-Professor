# Vector Index Benchmark (Phase 4)

Measured on 2026-11-19 with `scripts/benchmark_vector_store.py`. The raw output is in
[vector_index_benchmark.json](vector_index_benchmark.json); the per-paper row comes from a
separate 20-query measurement.

**Setup:**
- **Model:** embedding set 1, `BAAI/bge-small-en-v1.5` @ `5c38ec7c405e`, 384-d, cosine, normalised.
- **Corpus:** 28,000 child chunks.
- **Database:** pgserver, PostgreSQL 16.2 + pgvector 0.6.2.
- **Hardware:** Intel Core Ultra 7 155H on CPU. The clock read 1.4 GHz during the run, so
  absolute timings are conservative. Latencies are client-side and include the local round trip.

## Index configuration and recall

- **Index:** HNSW, `vector_cosine_ops`, `m = 16`, `ef_construction = 64` (pgvector defaults).
  It is partial per embedding set and built over `embedding::vector(384)`.
- **Build:** 7.2 s for 28,000 vectors; 57.2 MB.
- **Why HNSW at this scale:** exact search is only about 40–60 ms at p50, so it's acceptable
  as a fallback. HNSW is about 10× faster and keeps headroom as the corpus grows.

### 20 real questions

Queries are encoded with the query instruction; recall@10 is measured against exact
search.

| `hnsw.ef_search` | recall@10 | p50 ms | p95 ms |
|---|---|---|---|
| 40 (pgvector default) | 0.940 | 7.8 | 16.2 |
| 100 | 0.995 | 6.1 | 7.6 |
| **200 (chosen)** | **1.000** | 6.9 | 8.5 |
| exact (sequential scan) | 1.000 | 62.7 | — |

### 300 stored chunk vectors as queries

| `hnsw.ef_search` | recall@10 | chunk finds itself first | p50 ms |
|---|---|---|---|
| 40 | 0.990 | 0.990 | 1.9 |
| 100 | 0.999 | 0.997 | 2.7 |

"Finds itself first" is below 1.0 because of the 59 groups of identical chunks: a twin
with distance 0 can rank first.

**Decision: `ef_search = 200`.**
- It gives the highest recall measured, and the cost is less than 1 ms over 100.
- It meets the Phase 2 target (HNSW recall ≥ 0.98 against exact).
- A larger candidate list protects filtered queries; see below.

## Metadata filtering

pgvector 0.6.2 has no iterative index scans (they arrived in 0.8), so a `WHERE` filter is
applied after the HNSW scan returns its `ef_search` candidates.

| Query (k = 10) | ef 40 | ef 100 | ef 200 | Exact |
|---|---|---|---|---|
| Exclude reference / appendix / template chunks: rows returned | 9.9 | 10 | 10 | 10 |
| Same filter: recall@10 | 0.91 | 1.0 | 1.0 | — |
| Same filter: p50 ms | 4.1 | 4.3 | 7.0 | 292 |
| One paper via `chunks.arxiv_id` join: p50 ms | 186 | 170 | 152 | 213 |
| One paper via `chunk_embeddings.file_sha256` (exact, indexed): p50 ms | — | — | — | **1.1** |

**For Phase 5:**
- Use `ef_search = 200` for corpus-wide queries, including type filters.
- For per-paper or other highly selective filters, filter on `chunk_embeddings.file_sha256`.
  It's an exact search over about 130 rows via `chunk_embeddings_file`, not the HNSW path.
- On PostgreSQL 17 + pgvector 0.8.7 (production image), `hnsw.iterative_scan` can replace this.
  It's untested here.

## Throughput, memory and storage

**Embedding throughput:**
- Full run: 27,340 chunks in 2,602 s of model time, **10.5 chunks/s**.
- Sample of 512 real inputs: batch 16 gives 10.8 chunks/s and batch 32 gives 7.9 chunks/s,
  so batch 16 is the default.

**Database inserts:** 311 rows/s, 87.9 s total. Each batch is one transaction: a cache
insert plus a COPY into `chunk_embeddings`.

**Queries:**
- Query encoding: 78 ms at p50, 96 ms at p95.
- End-to-end, encoding plus HNSW at ef 200: about 85 ms at p50.

**Memory:** about 572 MB RSS for the loaded model; 813 MB at peak while embedding.

**Storage:**

| Object | Size |
|---|---|
| `chunk_embeddings` (table + PK + indexes) | 116.5 MB |
| `embedding_cache` | 60.8 MB |
| HNSW index | 57.2 MB |

**Model load:** 25.7 s from the local cache.

**Caching and concurrency:**
- The content-addressed cache makes re-indexing after Phase 3 reprocessing cost seconds
  (measured: 119 chunks restored in 1.6 s).
- Extra concurrency isn't used: one process already uses all PyTorch threads, and the
  corpus embeds in 45 minutes.
