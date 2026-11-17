# Project State

Persistent project memory. Read this first when resuming work. It is updated
at every major milestone and at the end of every phase.

_Last updated: 2026-11-17, end of Phase 2._

## Objective

Build a high-quality, advanced RAG system over a corpus of AI-safety research
papers. Answers must be grounded, cited (paper, version, section, page) and
evaluated.

## Current phase

- **Phase 0 (foundation): complete.**
- **Phase 1 (dataset intelligence and forensic analysis): complete.**
- **Phase 2 (architecture and technology selection): complete.**
- **Next: Phase 3, implementation of milestones M0–M1** (environment, then
  extraction and metadata loading), following the `ARCHITECTURE.md` §18
  roadmap.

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
| Parsing | PyMuPDF plain text, a per-page quality gate with pypdf fallback, PyMuPDF `find_tables` on caption pages; no OCR | Phase 1 |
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

## Key decisions (details in Decisions.md and ARCHITECTURE.md §5)

1. The dataset is read-only and outside the repo. Metadata has two layers
   (registry verified vs PDF extracted).
2. There is no RAG framework; the stages sit behind typed `Protocol`s
   (ARCHITECTURE.md §16).
3. The model-selection rules were fixed before measurement:
   - **Embedding:** bge-small is selected.
   - **Reranking:** demoted to an experiment.
   - **Hybrid:** kept as provisional, behind a gold-set gate.
4. Citations come from Claude `search_result` blocks. Each citation maps
   deterministically to a chunk, version, page and section, and is verified
   on every answer.
5. Secrets never pass through settings objects. The database is bound to
   loopback only, and the model has no tools, which blunts injection from
   untrusted paper text.

## Git status

- Branch `main`. No remote is configured, and nothing has been pushed.
- Repo-local identity: `Aasthik`.
- Phase 2 commits (oldest first):
  1. `build(deploy): add PostgreSQL 17 + pgvector + pg_textsearch compose scaffolding`
  2. `feat(db): add pgvector schema migrations, migration runner and service settings`
  3. `feat(eval): add retrieval metrics and model-selection benchmark`
  4. `docs(architecture): document phase 2 architecture, technology decisions and roadmap`
     (the commit that adds this file's current version)
- After commit 4 the working tree is expected to be clean. Always verify
  with `git status`.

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

- **Silver-set bias:** the silver labels favour lexical retrieval, so the
  hybrid and reranker conclusions are provisional until the gold set
  (M4).
- **Owner-visible trade-off:** Qwen3-Embedding-0.6B is the best dense
  model measured (hybrid mean MRR@10 0.938 vs bge-small's 0.915, and it
  beats BM25 on title queries). It failed the pre-registered cost rule on
  this CPU (about 9.8 h to embed, 608 ms per query). It is the first
  replacement candidate if the M4 gold set shows dense retrieval is the
  bottleneck.
- **Both rerankers hurt quality:** MiniLM and bge-reranker-base lowered
  silver MRR and took 2.2 s and 13.3 s per query, so reranking is off by
  default.
- **PyMuPDF licence:** it is AGPL-3.0, which is acceptable for private use.
  Replace it with pypdfium2 + pypdf if the system is ever distributed or
  served to third parties.
- **Carried over from Phase 1:** the profiler's structural statistics are
  blind to 2412.04984's lost pages, and the Docling timings were
  contaminated by concurrent jobs.
- **No automatic pre-commit hook:** run the checks manually.

## How to resume (exact steps)

```bash
cd C:/Users/aasth/RAG
git status && git log --oneline | head -6       # clean tree; latest = phase 2 docs commit
.venv/Scripts/python -m pip install -e ".[dev,profiling]"
.venv/Scripts/python -m pytest                   # expect all tests passing (pgserver-backed DB tests included)
# Optional, to re-run the model benchmark (≈ 1–2 h on this CPU):
#   pip install -e ".[retrieval-eval]"; set HF_HUB_DISABLE_XET=1; see README "Retrieval benchmark"
```

Read, in order: `PROJECT_STATE.md` → `ARCHITECTURE.md` (§3–§10, §16, §18) →
`docs/experiments/RETRIEVAL_BENCHMARK.md` → `docs/DATASET_PROFILE.md` →
`Decisions.md` → `CODE_UNDERSTANDING.md`.

## Next phase: Phase 3 (start of implementation)

1. **M0 (environment):**
   - The owner installs WSL 2.
   - `docker compose -f deploy/docker-compose.yml --env-file .env up -d db`
   - `python -m rag_papers.db.migrate`
   - **Accept when:** 0001–0003 are applied and `pg_textsearch` loads.
2. **M1 (extraction + metadata load):**
   - **Build:** `rag_papers.ingest` implementing the `PageExtractor`
     Protocol. That covers PyMuPDF plain text, the per-page gate
     (structured/plain ≥ 0.5, one-char lines ≤ 0.5, garbage ≤ 0.01) and the
     pypdf fallback. Load `documents`, `document_files` and `pages` inside an
     `ingestion_runs` record.
   - **Accept when:** 212/212 papers are loaded, the fallback triggers on
     2412.04984's lost pages, and a re-run changes nothing.
   - **Tests:** synthetic PDFs, plus an end-to-end run on pgserver while
     Docker is unavailable.
3. **Then M2 (structure and chunking) and M3 (indexing)** per the roadmap.
   Each milestone ends with tests, docs and a commit.
