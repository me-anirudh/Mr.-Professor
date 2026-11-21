# Project State

Persistent project memory. Read this first when resuming work. It is updated
at every major milestone and at the end of every phase.

_Last updated: 2026-11-21, end of Phase 5._

## Objective

Build a high-quality, advanced RAG system over a corpus of AI-safety research
papers. Answers must be grounded, cited (paper, version, section, page) and
evaluated.

## Current phase

- **Phase 0 (foundation): complete.**
- **Phase 1 (dataset intelligence and forensic analysis): complete.**
- **Phase 2 (architecture and technology selection): complete.**
- **Phase 3 (document ingestion pipeline, roadmap M1–M2): complete.**
- **Phase 4 (embeddings, vector storage and indexing: roadmap M3 dense part): complete.**
- **Phase 5 (advanced hybrid retrieval and reranking: roadmap M4): complete.**
- **Next: Phase 6, grounded generation with citations (M5).** Not started.

## Dataset: verified findings

Full report: `docs/DATASET_PROFILE.md`. Machine-readable data:
`docs/dataset/`. All figures below are reproduced by
`scripts/profile_dataset.py all`.

### Composition and integrity

| Item | Verified value |
|------|----------------|
| Location (read-only, outside repo; `DATASET_DIR` in `.env`) | `C:\Users\aasth\Documents\ai_safety_dataset\ai_safety_dataset\papers` |
| Files / valid PDFs / unreadable | 212 / 212 / 0. All open in PyMuPDF and pypdf, page counts agree, none encrypted, all have `%%EOF`. |
| Layout | 212 directories named by arXiv ID, each with exactly one `paper.pdf` |
| Size | 575,513,658 bytes (548.9 MiB); per file 130 KB – 39.9 MB, median 1.26 MB |
| Pages / words | 6,343 pages (5–231 per paper, median 24); about 3.27M words (median about 12k) |
| PDF class | 211 digital, 1 mixed (one image-only page), 0 scanned, 0 OCR text layers |

### Metadata

- **Registry:** all 212 arXiv IDs resolve. The registry supplies title,
  authors, abstract, dates, categories and latest version.
- **Versions:** 13 PDFs are older than the latest arXiv version, and 7 have
  no arXiv stamp (Word, InDesign or Chrome renderings).
- **Venue and DOI:** sparse. Only 7 DOIs and 5 journal_refs exist; venue
  hints appear mostly in free-text comments (114).
- **Recency:** 175 of 212 papers were first published in 2025–2026.
- **Primary categories:** cs.CR 60, cs.LG 55, cs.AI 46, cs.CL 33, other 18.

### Structure and content

- 207 papers have a recognisable academic structure.
- 156 have a PDF outline (56 do not).
- 71 papers are more than half two-column.
- Captions: figures in 202 docs (2,048 in total), tables in 180 docs
  (1,657 in total).
- Numbered equations appear in 114 docs, and 73 are math-dense.
- 36 docs have heavy monospace content (code or prompt transcripts).
- 21 docs contain literal jailbreak or prompt-injection strings.

### Extraction quality

- Structured extraction recovers 99.48% of plain-text characters.
- Native reading order is correct on the sampled two-column papers.
- **Isolated failure:** 2412.04984 is glyph-fragmented (56 pages), and
  MuPDF structured extraction loses its text on 45 pages.
- Math-heavy papers have higher garbage-glyph rates (7 docs above 0.002).
- Pervasive noise: hyphenation (26.6k line-end breaks), detached diacritics
  (120 docs), ligatures (20 docs), repeating headers/footers (162 docs).

### Duplicates

- 0 exact duplicates and 0 near-duplicate papers.
- Report-series editions are related (International AI Safety Report 2025
  update vs 2026).
- The NeurIPS checklist boilerplate appears in 4 papers.
- 45 documents carry quality flags. Nothing was deleted.

### Parser comparison

Sample: 8 papers, first ≤40 pages each.

| Parser | Findings |
|--------|----------|
| pypdf / PyMuPDF (plain) | Fast (≤0.15 s/page). Correct order. Equations kept as linearised text. Tables flattened. |
| PyMuPDF `sort=True` | Damages two-column order. |
| pymupdf4llm | Markdown headings and tables at about 1.7 s/page. Shares MuPDF's text loss on 2412.04984. |
| Docling (default, CPU) | Good tables and headings. **Drops every display equation** (202 placeholders). 2.7–148 s/page; table-dense pages are very slow. |

### Domain (inferred)

- Agents and tool use / prompt injection; jailbreaks; privacy and attacks;
  deception and backdoors; frontier governance; CoT monitoring; emergent
  misalignment; safe RL; SAEs; weak-to-strong generalisation.
- Clusters overlap heavily (silhouette ≤0.035).

## Architecture (Phase 2, details in ARCHITECTURE.md)

| Layer | Selected | Evidence |
|-------|----------|----------|
| Backend / API | Python 3.11, FastAPI (M6) | Single-language stack; async SSE |
| Orchestration | Custom typed pipeline; no LangChain or LlamaIndex | Custom quality gates and citations; per-stage traces |
| Parsing | PyMuPDF `dict` blocks, a per-page quality gate with pypdf / plain-text fallback, `find_tables` on caption pages, selective RapidOCR on image-only pages (Phase 3) | Phase 1, Phase 3 run |
| Database | PostgreSQL 17 + pgvector 0.8.7 (HNSW, cosine) | Mandated; one transactional store |
| Lexical | pg_textsearch 1.5.1 BM25 (built-in FTS fallback) | Strongest silver retriever (mean MRR@10 0.939) |
| Embeddings | `BAAI/bge-small-en-v1.5` (384-d, local CPU) | Pre-registered rule; ties bge-base at 2.4× the speed |
| Fusion | RRF k=60, BM25 + vector; **provisional** | On silver, hybrid (0.915) is below BM25 (0.939); the M4 gold gate decides |
| Reranker | **Off by default** (experiment) | MiniLM lowered silver MRR and took 2.2 s/query; no candidate met the rule |
| LLM | Claude Opus 5.5 (`claude-opus-5-5`) via the Anthropic SDK; `search_result` blocks plus native citations, streaming, refusal fallbacks | Official docs; about $0.048 per answer (estimate) |
| Frontend | React + TypeScript + Vite SPA (M7) | Citation-centric UI |
| Evaluation | Custom harness: silver (424 queries) plus gold (≥80, M4), structural citation checks, LLM judge | |
| Deployment | Docker Compose, single node, loopback | `deploy/` |

## Environment findings (2026-11-17)

- **Hardware:** Intel Core Ultra 7 155H (16 cores / 22 threads), 15.5 GB
  RAM, Intel Arc iGPU (no CUDA).
- **PyTorch:** CPU-only. Measured throughput on 250-word chunks: bge-small
  about 6.5 chunks/s, bge-base about 2.7 chunks/s, Qwen3-Embedding-0.6B
  0.37 chunks/s (benchmark run; 608 ms per query). Thread count barely changes these. bfloat16 weights are
  slower than float32 on this CPU, so load models with
  `model_kwargs={"dtype": torch.float32}`.
- **Docker:** Docker Desktop is installed, but **WSL is not installed**, so
  no Linux containers can run (see Blockers).
- **PostgreSQL:** not installed natively. Tests use `pgserver` (pip; PG 16.2
  + pgvector 0.6.2).
- **HuggingFace:** downloads must set `HF_HUB_DISABLE_XET=1`. The Xet
  transfer stalled on this network; plain HTTPS runs at about 1–2 MB/s.
  Models are cached in `~/.cache/huggingface`.

## Completed work

- **Phase 0:** repository, hygiene checker, docs.
- **Phase 1:** read-only profiling package and reports (`docs/DATASET_PROFILE.md`,
  `docs/dataset/`).
- **Phase 2:**
  - `ARCHITECTURE.md`: system design, technology records, data model, APIs,
    evaluation, security, deployment and the M0–M8 roadmap.
  - `docs/experiments/RETRIEVAL_BENCHMARK.md`: measured embedding and
    reranker selection, with selection rules fixed before the results were
    seen.
  - `db/migrations/0001–0003` + `rag_papers.db.migrate`: tested on real
    Postgres (pgserver).
  - `load_service_settings()`: validated configuration with no secrets.
    `.env.example` rewritten.
  - `deploy/`: Docker Compose and the Postgres image (pgvector +
    pg_textsearch), statically validated only.
  - `rag_papers.evaluation.metrics`: Recall@k, MRR and RRF, tested.

- **Phase 3 (ingestion, `src/rag_papers/ingest/`):**
  - Discovery, gated extraction, selective OCR, tables, block
    classification, NFC normalisation with raw text kept, section
    structuring, metadata with provenance and parent–child chunking.
  - An incremental, resumable runner with a CLI, the ingestion report
    and a provenance audit.
  - Migrations 0004–0005.
  - A chunking experiment (`docs/experiments/CHUNKING_EXPERIMENT.md`).
- **Phase 4 (embeddings, `src/rag_papers/index/`):**
  - Migration 0006: versioned embedding sets, dimension-bound vectors,
    a content-addressed cache, and run and failure tables.
  - A verified local bge-small embedder.
  - An incremental, resumable indexer with a CLI and storage
    validation.
  - The HNSW benchmark (`docs/experiments/VECTOR_INDEX_BENCHMARK.md`).
- **Phase 5 (retrieval, `src/rag_papers/retrieval/`):**
  - Query processing, filter compilation, dense (pgvector) and BM25 retrievers (FTS for
    comparison), RRF / normalised fusion, dedupe, per-paper cap, optional cross-encoder
    reranking, and neighbour / parent context expansion.
  - An inspectable `RetrievalResult`, plus the `search` CLI (`--explain`, `--json`).
  - A 90-question dev set and an evaluation harness
    (`docs/experiments/RETRIEVAL_EVALUATION.md`); defaults are set from it.

## Ingestion: verified results (Phase 3)

Source: [docs/ingestion/INGESTION_REPORT.md](docs/ingestion/INGESTION_REPORT.md)
(generated from the database; parser 1.0.2, chunker 1.0.2).

- **Documents:** 212/212 processed, **0 failed**, 0 unsupported or
  duplicate. PDF classes: 209 digital, 3 mixed.
- **Rows:**

  | Table | Rows |
  |---|---|
  | pages | 6,343 |
  | sections | 6,966 |
  | blocks | 154,931 |
  | child chunks | 28,000 |
  | parent chunks | 8,251 |
  | metadata values | 3,652 |
  | warnings | 156 |

- **Chunk sizes:** child chunks have mean 201, p95 313 and max 400
  tokens; the max equals the configured limit.
- **Extraction:**
  - Per page: 6,274 pymupdf-dict, 64 pypdf, 2 plain-text fallback,
    3 OCR.
  - 112 pages failed the gate and are flagged; their text is kept.
- **Run times on this laptop:**
  - Full run: 1,396 s (run 1) to 5,444 s (run 4). The longer runs were
    on battery, with the CPU held at 1.4 GHz. Run 7 (final versions,
    208 files) took 1,477 s.
  - Unchanged re-run: 1.5 s.
- **Verified:**
  - **Idempotency:** a re-run gives 212 unchanged and identical row
    counts.
  - **Dataset untouched:** all 212 files have identical SHA-256, size
    and mtime before and after runs 3–8.
  - **Provenance audit:** `scripts/audit_chunk_provenance.py` passes on
    all 28,000 child chunks.
  - **Crash durability:** covered by a test, not by a real crash of a
    corpus run.
- **Weak spots (all still processed, flagged in `ingestion_warnings`):**
  - **2412.04984:** 56 fallback pages, the known MuPDF loss; pypdf
    recovered the text.
  - **Degraded text:** fallback text is still fragmented on one page
    each of 1805.00899, 2605.12798 and 2605.16282.
  - **High garbage ratio:** 14 papers, notably 2410.01212 (13 pages) and
    2610.01995 (11 pages).
  - **OCR:** 3 image-only pages (2209.10652 p33, 2512.18311 p90,
    2602.21012 p1).
  - **No bibliography section detected:** 16 papers.
  - **Outline mismatch:** 4 papers with < 50% of outline entries matched
    fall back to heuristic headings.
- **Template sections:** 5 checklists are tagged `template` (61 chunks,
  excluded from default retrieval): the 4 NeurIPS checklists Phase 1 found
  plus an AISTATS reproducibility checklist (2502.05163).
- **Metadata:** title, authors, year, abstract, categories and arXiv
  version are resolved for 100% of papers. Coverage is lower for venue
  (48%), keywords (13%), DOI (4%) and publisher (0%). These fields are
  left missing, never guessed.

## Embeddings and vector index: verified results (Phase 4)

- **Model:**
  - `BAAI/bge-small-en-v1.5` @ `5c38ec7c405e…`, 384-d, CLS pooling,
    L2-normalised, cosine distance, 512-token limit, MIT licence.
  - Verified from the cached files and the model card. The model is
    checked at load time.
  - Runs locally on CPU: no API, no cost, no credentials.
- **Embedding set 1 (active):**
  - **28,000 / 28,000** eligible child chunks embedded; **0 failed**,
    0 missing, 0 invalid inputs, 0 over-long inputs.
  - Inputs ran 252 tokens at p50 and 446 at max, so nothing was
    truncated.
  - 72 chunks share an identical input with another chunk (59 groups of
    repeated boilerplate); each distinct input was embedded once.
- **Storage checks:** `python -m rag_papers.index verify` passes every
  check:
  - 212/212 processed files ↔ active documents;
  - dimensions and unit norms;
  - no stale, parent-attached or orphaned vectors;
  - cache consistent in both directions;
  - no duplicate keys;
  - valid page ranges;
  - a valid HNSW index.
- **Idempotency:** a re-run gives 0 candidates in 0.4 s, `succeeded`,
  and an identical fingerprint over chunk ids, input hashes and vector
  values.
- **Recovery:** the first full run stopped after 656 vectors (a bug, now
  fixed). The resumed run kept them and embedded only the remaining
  27,344.
- **Incremental update:** reprocessing paper 2305.18290 in Phase 3
  regenerated its 119 chunk ids; all 119 vectors were restored from the
  cache in 1.6 s, with 0 re-embedded.
- **Index:**
  - HNSW `m=16`, `ef_construction=64`, partial for set 1 over
    `embedding::vector(384)`; built in 7.2 s, 57 MB.
  - Query setting `ef_search=200`: recall@10 = 1.0 on 20 real
    questions (0.94 at the default 40), 6.9 ms p50, against 63 ms for
    exact search.
- **Throughput:**
  - Embedding: 10.5 chunks/s (2,696 s for 27,340 chunks; CPU at
    1.4 GHz).
  - Inserts: 311 rows/s.
  - Query encoding: 78 ms at p50.
- **Memory:** 813 MB RSS at peak.
- **Storage:** `chunk_embeddings` 116.5 MB, cache 60.8 MB.

## Retrieval: verified results (Phase 5)

Details: `docs/experiments/RETRIEVAL_EVALUATION.md`, ARCHITECTURE §8.3.

- **Corpus searched:**
  - 28,000 child chunks of 212 papers.
  - References and templates are excluded by default; appendices are kept.
  - The BM25 index builds in 7 s and is cached; it holds 272 acronyms mined from the
    corpus.
- **Dev set** (`eval/retrieval/dev_v1.jsonl`): 90 questions in 12 categories: exact
  phrase, title, author, method, conceptual, paraphrase, multi-concept, comparison,
  limitation, results, filtered and out of scope. Relevance comes from SQL phrase
  matches, registry metadata or title-based paper sets. It is not human-labelled.
- **Paper-level MRR@10 / Recall@10 on the dev set (71 paper-level questions):**

  | Configuration | MRR@10 | Recall@10 |
  |---|---|---|
  | dense | 0.918 | 0.749 |
  | BM25 | 0.921 | 0.761 |
  | hybrid RRF | 0.951 | 0.746 |
  | **defaults** (hybrid + appendices + cap 2) | **0.961** | **0.869** |

- **Silver set (424 queries), mean MRR@10:** hybrid 0.984, dense 0.973, BM25 0.982,
  FTS 0.596. The Phase 2 reference was 0.915–0.939, with different chunking.
- **Exact phrases (15 questions):**

  | Configuration | Hit@1 | P@5 |
  |---|---|---|
  | BM25 alone | 0.87 | 0.81 |
  | hybrid | 0.73 | 0.57 |
  | defaults (cap 2) | 0.87 | 0.44 |

  The cap lowers P@5 because a phrase repeats within one paper.
- **Rejected after measurement:**
  - Acronym expansion: MRR 0.932.
  - Decomposition: 0.950, no gain.
  - FTS: 0.638.
  - Reranking:
    - MiniLM: 0.912 MRR, 1.3 s per query.
    - bge-reranker-base: 0.883 MRR, 10.7 s per query.

  Each remains available as an option.
- **Insufficient-evidence flag:** dense < 0.62 and lexical coverage < 0.8. It flags 2/4
  out-of-scope questions, 0/86 in-scope and 0/424 silver.
- **Latency with defaults,** including encoding and context: p50 39 ms, p95 88 ms
  (dense 28 ms, BM25 2 ms, context 5 ms). Warm-up, once per process, takes 7.9 s.
- **Tests:** 196 pass (27 retrieval tests, including the real MiniLM cross-encoder).

## Key decisions (details in Decisions.md and ARCHITECTURE.md §5)

1. The dataset is read-only and outside the repo. Metadata has two layers
   (registry verified vs PDF extracted).
2. There is no RAG framework; the stages sit behind typed `Protocol`s
   (ARCHITECTURE.md §16).
3. The model-selection rules were fixed before measurement:
   - **Embedding:** bge-small is selected.
   - **Reranking:** demoted to an experiment.
   - **Hybrid:** adopted. It passed the gate on the Phase 5 dev set (0.951 vs BM25's
     0.921).
4. Citations come from Claude `search_result` blocks. Each citation maps
   deterministically to a chunk, version, page and section, and is verified
   on every answer.
5. Secrets never pass through settings objects. The database is bound to
   loopback only, and the model has no tools, which blunts injection from
   untrusted paper text.

## Git status

- Branch `main`. No remote is configured, and nothing has been pushed.
- Repo-local identity: `Aasthik`.
- Phase 3 commits (oldest first):
  1. `feat(db): add ingestion tracking, block provenance and metadata provenance schema`
  2. `feat(ingest): add document discovery and versioned ingestion configuration`
  3. `feat(ingest): add gated extraction, selective OCR, tables, block classification, normalisation and section structuring`
  4. `feat(ingest): add provenance-tracked metadata extraction and structure-aware parent-child chunking`
  5. `feat(ingest): add incremental, checkpointed ingestion runner with storage, reports and CLI`
  6. `perf(ingest): choose chunk size and overlap from a measured experiment`
  7. `fix(ingest): classify near-margin page numbers and record partially included blocks`
  8. `fix(ingest): make per-document checkpoints durable and keep workers busy`
  9. `docs(ingest): add the verified full-corpus ingestion report`
  10. `fix(ingest): detect checklist headings the outline omits as template sections`
  11. `docs: record phase 3 completion, refreshed report and phase 4 handoff`
- Phase 4 commits (oldest first):
  1. `feat(db): add versioned embedding sets, content-addressed vector cache and embedding run tracking`
  2. `feat(index): add verified local embedder and incremental, resumable embedding indexer with storage validation`
  3. `fix(index): embed identical inputs once and tolerate cached inputs on store`
  4. `fix(index): make a no-op embedding run succeed with the real tokenizer`
  5. `perf(index): measure the vector index and choose ef_search from real queries`
  6. `docs: record phase 4 completion, verified index statistics and phase 5 handoff`
- Phase 5 commits (oldest first):
  1. `feat(retrieval): add modular hybrid retrieval engine with filters, fusion, dedupe and context expansion`
  2. `feat(eval): evaluate retrieval configurations and set evidence-based retrieval defaults`
  3. `docs: record phase 5 completion, retrieval results and phase 6 handoff`
     (the commit that adds this version)
- Always verify with `git status`.

## Blockers (need the owner)

1. **WSL 2 for Docker.** Run `wsl --install` (needs admin and a reboot),
   then start Docker Desktop. Without it, the Postgres image (pgvector
   0.8.7 + pg_textsearch) can't be built or run. Migration 0003 and HNSW
   iterative scans stay untested, and milestone M0 can't complete.
2. **Anthropic credentials.** Generation (M5) needs `ANTHROPIC_API_KEY` in
   `.env` or an `ant auth login` profile. Nothing is configured, and it is
   never committed.
3. **Model cost choice (optional).** The default is Claude Opus 5.5. A
   cheaper model (Sonnet 5.5 or Haiku 5.5) is a one-line configuration
   change, but whether to use one is the owner's decision.

## Outstanding issues

- **No human gold set yet:** the Phase 5 dev set is assistant-labelled.
  Its relevant-paper sets may be incomplete, so measured MRR is a lower bound.
  A human review of `eval/retrieval/dev_v1.jsonl` is the next step for
  evaluation quality.
- **Owner-visible trade-off:** Qwen3-Embedding-0.6B is the best dense
  model measured (hybrid mean MRR@10 0.938 vs bge-small's 0.915, and it
  beats BM25 on title queries). It failed the pre-registered cost rule on
  this CPU (about 9.8 h to embed, 608 ms per query). It is the first
  replacement candidate if the M4 gold set shows dense retrieval is the
  bottleneck.
- **Both rerankers hurt quality:** this was measured on the silver set in
  Phase 2 and again on the dev set in Phase 5. Reranking is off by default.
- **PyMuPDF licence:** it is AGPL-3.0, which is acceptable for private use.
  Replace it with pypdfium2 + pypdf if the system is ever distributed or
  served to third parties.
- **Carried over from Phase 1:** the profiler's structural statistics are
  blind to 2412.04984's lost pages, and the Docling timings were
  contaminated by concurrent jobs.
- **No automatic pre-commit hook:** run the checks manually.
- **Phase 3 limitations:**
  - Two bare page numbers remain inside an OCR block (2512.18311 p90)
    and a detected table cell (2610.01365 p7).
  - Tables are only searched on pages with a table caption, so tables
    without a caption are kept as text blocks.
  - Equations stay inline as linearised text; there is no LaTeX
    recovery.
  - Reading order on complex layouts follows MuPDF's block order.
  - Heading detection is heuristic for 59 papers.
  - The dev database is pgserver (PG 16.2 + pgvector 0.6.2). The
    production image (PG 17 + pg_textsearch) is still untested
    (blocked on WSL).
- **Phase 4 limitations:**
  - **Duplicate chunks:** 59 groups of identical child chunks (repeated
    running titles, "(Continued on next page)", repeated figure-axis
    text) are embedded and searchable. Phase 5 should collapse
    identical results; Phase 3 could filter them.
  - **Filtering:** pgvector 0.6.2 (dev) post-filters HNSW results. Use
    `ef_search=200` and the `file_sha256` path for per-paper search.
    Iterative scans on the production image are untested.
  - **Production database untested:** the PG 17 / pgvector 0.8.7 image
    still needs WSL, so all measurements are on pgserver (PG 16.2 /
    pgvector 0.6.2).
  - **Small benchmark:** recall on real questions comes from 20
    questions; the 300 stored-vector queries corroborate it.
  - **Throughput limits:** CPU-only, about 10 chunks/s. A full
    re-embedding (new model) takes about 45 minutes.
  - **Real-model test coverage:** one real-model test, skipped when the
    model isn't cached. The other index tests use a fake embedder over a
    real database.
- **Phase 5 limitations:**
  - BM25 runs in the application (bm25s; memory use not measured). pg_textsearch
    still needs the production image.
  - The per-paper cap of 2 favours paper diversity over passages from a single
    paper. Use `max_per_paper=0` for phrase lookups or single-paper questions.
  - The insufficient-evidence flag rests on 4 out-of-scope questions: it is weak.
  - Exact-phrase questions rank better with BM25 alone; there is no intent
    routing.
  - FTS is slow on long queries (about 36 s for 150 words). It is a comparison
    retriever only.
  - Query rewriting for follow-up turns, multi-query and HyDE need an LLM, so
    they are deferred to Phase 6 or later.
  - Filters parsed from the question are conservative: an author or ID applies
    only when it matches the corpus. Years are parsed from fixed phrasings.
- **Runner throughput:** a single huge paper is processed by one worker
  (no intra-document parallelism). On battery the full run took up to
  91 minutes.

## How to resume (exact steps)

```bash
cd C:/Users/aasth/RAG
git status && git log --oneline | head -10      # clean tree; latest = phase 5 docs commit
.venv/Scripts/python -m pip install -e ".[dev,profiling]"
.venv/Scripts/python -m pip install -e ".[retrieval]"            # BM25 + query embedder
.venv/Scripts/python -m pytest                   # expect 196 passed (pgserver-backed DB tests included)
# .env: DATASET_DIR=..., DATABASE_URL=pgserver:./data/pgdb (dev DB, git-ignored)
HF_HUB_OFFLINE=1 .venv/Scripts/python -m rag_papers.ingest run   # 212 unchanged in seconds
.venv/Scripts/python scripts/audit_chunk_provenance.py           # expect "all checks passed"
.venv/Scripts/python -m pip install -e ".[index]"                # embedding runtime
HF_HUB_OFFLINE=1 .venv/Scripts/python -m rag_papers.index embed  # 0 candidates when up to date
.venv/Scripts/python -m rag_papers.index verify                  # expect OK; add --recall to measure
HF_HUB_OFFLINE=1 .venv/Scripts/python -m rag_papers.retrieval search "how does GCG work?" --explain
HF_HUB_OFFLINE=1 .venv/Scripts/python scripts/evaluate_retrieval.py run --sets dev --configs hybrid_keep_appendix_cap2
```

If `data/pgdb` is missing, the same `run` command rebuilds it from the PDFs
(about 25 min on mains power), and `index embed --activate` re-embeds
it (about 45 min).

Read, in order: `PROJECT_STATE.md` → `ARCHITECTURE.md` (§6–§8, §16, §18) →
`docs/ingestion/INGESTION_REPORT.md` → `docs/experiments/CHUNKING_EXPERIMENT.md`
→ `Decisions.md` → `CODE_UNDERSTANDING.md`.

## Next phase: Phase 6 (grounded generation with citations: M5)

**Blocker:** Anthropic credentials. Set `ANTHROPIC_API_KEY` in `.env` or create an
`ant auth login` profile; never commit it. Default model: `claude-opus-5-5`
(ARCHITECTURE §5.8).

**Retrieval API Phase 6 calls:**

```python
from rag_papers.retrieval.pipeline import RetrievalPipeline
from rag_papers.retrieval.types import Filters

pipe = RetrievalPipeline(conn, cache_root=settings.data_dir / "retrieval" / "bm25")
pipe.warm_up()                                  # once per process (~8 s)
res = pipe.search(question, Filters(...))       # defaults: k=10, hybrid RRF, cap 2
```

- **`res.candidates`** are ordered by `final_rank`. Each candidate carries:
  - `provenance()`: arxiv_id, title, file_sha256, section path and type, pages,
    chunk_id, chunk_type;
  - `year`, `authors`;
  - `text`: the matched child chunk;
  - `context`: `{strategy, chunk_ids, text, tokens, pages, shared_with}`, the evidence
    to send to the LLM; `shared_with` marks overlapping contexts to merge;
  - `ranks` / `scores` per stage.
- **`res.insufficient`:** the abstention signal for the answer policy (§10). Still
  answer "not found in the corpus" when the passages don't support the question.
- **`res.query.text`** is the original question. `res.query.notes` lists the filters
  parsed from it, to show the user.
- The file version for a citation is
  `document_files.ingested_version WHERE sha256 = file_sha256` (NULL if the PDF has no stamp;
  `documents.registry_latest_version` is the fallback).

**M5 to-do (ARCHITECTURE §10, §18):**
- A Claude client: streaming, prompt caching for the system prompt, refusal handling,
  model fallbacks.
- One `search_result` block per context unit:
  - `source = arxiv:<id>v<version>#chunk=<chunk_id>`;
  - `title = <title> — <section> (p. a–b)`;
  - content split into paragraph text blocks;
  - merge results whose context is in `shared_with`.
- A deterministic citation verifier (block → chunk, exact `cited_text`,
  `uncited_claims`) and an abstention path.
- Prompt-injection tests: paper text is data, never instructions.
- An answer evaluation over the dev set: citation precision, support (LLM judge) and
  abstention on the out-of-scope questions.
- LLM-dependent query features (follow-up rewriting; multi-query or HyDE only if the
  evaluation shows recall gaps) belong here or in M6.

**Not done in Phase 5 (by design):** answer generation, API, UI.
