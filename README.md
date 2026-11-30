# Mr Proffessor

A retrieval-augmented question-answering system over a corpus of about **212
AI-safety research papers**. The goal is precise answers grounded in the
papers, with citations a reader can verify. Question answering is orchestrated with
LangGraph, using the existing hybrid retrieval and citation validation stages.

The Python import package remains `rag_papers`; the distribution name is `mr-proffessor`.

> **Status: Phase 4 (embeddings and vector storage) is complete.** All 212 papers are
> extracted, structured, chunked and stored with block-level provenance
> ([docs/ingestion/INGESTION_REPORT.md](docs/ingestion/INGESTION_REPORT.md)).
> The architecture and roadmap are in [ARCHITECTURE.md](ARCHITECTURE.md).
> All 28,000 child chunks are embedded and indexed in pgvector
> ([docs/experiments/VECTOR_INDEX_BENCHMARK.md](docs/experiments/VECTOR_INDEX_BENCHMARK.md)).
> Hybrid retrieval is implemented and evaluated
> ([docs/experiments/RETRIEVAL_EVALUATION.md](docs/experiments/RETRIEVAL_EVALUATION.md)).
> Grounded generation with validated citations and the HTTP API are implemented; the
> live Claude path needs your Anthropic credentials (see below). **The UI is not
> implemented yet.** See [PROJECT_STATE.md](PROJECT_STATE.md).

## Capabilities

| Capability | Status |
|------------|--------|
| Robust ingestion of research-paper PDFs (text, sections, tables, OCR fallback, metadata with provenance) | Implemented (Phase 3) |
| Structure-aware parent–child chunking | Implemented (Phase 3) |
| Embedding and vector indexing (versioned sets, HNSW) | Implemented (Phase 4) |
| Hybrid retrieval (dense + BM25, RRF, metadata filters, dedupe, context expansion; optional reranking) | Implemented (Phase 5) |
| Grounded answer generation with paper- and passage-level citations, claim-level validation | Implemented (Phase 6); live Claude run pending credentials |
| Evaluation harness: retrieval | Implemented (Phase 5) |
| Evaluation harness: answers (structural checks; LLM-judged quality pending) | Implemented (Phase 6) |
| HTTP API (FastAPI, conversations) | Implemented (Phase 6) |
| User interface | Not yet implemented |

The selected stack is PostgreSQL 17 with pgvector and pg_textsearch (BM25),
local CPU embedding and reranking models, and Claude for answers with native
citations, behind a FastAPI backend and a React frontend. See
[ARCHITECTURE.md](ARCHITECTURE.md) §4–§5 for every choice and its evidence.

## Prerequisites

- **Python 3.11** (3.11.x is tested; `<3.13` is enforced in `pyproject.toml`)
- **Git** 2.40 or later
- On Windows, the `py` launcher is used to select Python 3.11
- **Docker Desktop with WSL 2** to run the database container. On this
  machine WSL is not installed yet; tests use the `pgserver` pip package
  instead.
- An **Anthropic API key** (or an `ant auth login` profile). It is only needed
  from milestone M5, when answer generation is built.

## Setup

```bash
# 1. Create and activate a virtual environment
py -3.11 -m venv .venv            # Windows (python3.11 -m venv .venv elsewhere)
source .venv/Scripts/activate     # Git Bash  |  .venv\Scripts\Activate.ps1 in PowerShell
                                  # macOS/Linux: source .venv/bin/activate

# 2. Install the package with development and profiling tools
python -m pip install -e ".[dev,profiling]"   # add ,parser-eval for Docling (PyTorch, large)

# 3. Configure the environment
cp .env.example .env              # then edit .env; never commit it
```

`.env` must set `DATASET_DIR` to the directory that contains the papers. The
expected layout is one sub-directory per arXiv ID, each holding a
`paper.pdf`. The dataset stays outside this repository and is treated as
read-only. See [`.env.example`](.env.example) for every variable.

## Dataset profiling (Phase 1)

These commands are read-only with respect to the dataset. Outputs go to
`data/profile/`, which is git-ignored.

```bash
python scripts/profile_dataset.py all       # inventory, profile, arxiv, duplicates, domain, report
python scripts/compare_parsers.py           # sampled parser comparison (Docling is slow on CPU)
python scripts/profile_dataset.py report    # regenerate docs/DATASET_PROFILE.md + docs/dataset/*
```

The `arxiv` stage queries the public arXiv API, sending only arXiv IDs. It
caches the responses, so later runs are offline.

## Database (Phase 2 scaffolding)

```bash
docker compose -f deploy/docker-compose.yml --env-file .env up -d db   # needs Docker + WSL 2
python -m rag_papers.db.migrate                                         # applies db/migrations/
```

## Document ingestion (Phase 3)

Reads `DATASET_DIR` read-only and writes to `DATABASE_URL`. While Docker is
unavailable, the development database is a local pgserver instance:
`DATABASE_URL=pgserver:./data/pgdb` (git-ignored).

```bash
python -m rag_papers.db.migrate                       # apply db/migrations/
HF_HUB_OFFLINE=1 python -m rag_papers.ingest run      # incremental; unchanged files are skipped
python -m rag_papers.ingest run --only 2412.04984 --force   # reprocess selected papers
python -m rag_papers.ingest status                    # per-status counts, failures
python -m rag_papers.ingest report                    # -> docs/ingestion/INGESTION_REPORT.md + .json
python -m rag_papers.ingest inspect doc 2412.04984    # sections, pages, warnings
python -m rag_papers.ingest inspect chunk <chunk_id>  # chunk text with its source blocks
python -m rag_papers.ingest inspect page 2412.04984 3 # raw vs clean text, extractor, gate
python -m rag_papers.ingest metadata show 2412.04984  # every value with its source
python -m rag_papers.ingest metadata set 2412.04984 venue '"NeurIPS 2025"' --note "checked"  # JSON value
```

Settings (quality gate, OCR, chunk sizes) can be overridden with
`--config file.toml` (`[gate]` and `[chunk]` tables). Any change to the
settings or the parser or chunker version triggers reprocessing.

## Embeddings and vector index (Phase 4)

```bash
python -m pip install -e ".[index]"                        # local embedding runtime
HF_HUB_OFFLINE=1 python -m rag_papers.index embed --activate  # incremental; builds + validates the index
python -m rag_papers.index status                          # sets, coverage, recent runs
python -m rag_papers.index verify --recall                 # storage checks + HNSW recall/latency
python -m rag_papers.index prune --inactive-files          # dry run; add --yes to delete
HF_HUB_OFFLINE=1 python scripts/benchmark_vector_store.py  # -> docs/experiments/vector_index_benchmark.json
```

## Hybrid retrieval (Phase 5)

```bash
python -m pip install -e ".[retrieval]"   # BM25 + query embedder
HF_HUB_OFFLINE=1 python -m rag_papers.retrieval search "how does GCG find adversarial suffixes?" --explain
HF_HUB_OFFLINE=1 python -m rag_papers.retrieval search "reward hacking" --year-from 2024 --author Hubinger --json
HF_HUB_OFFLINE=1 python scripts/evaluate_retrieval.py run --sets dev silver   # all configs (rerankers are slow)
python scripts/evaluate_retrieval.py report    # -> docs/experiments/RETRIEVAL_EVALUATION.md
```

Defaults: dense + BM25 fused with RRF; at most 2 results per paper; references and
templates excluded; neighbour context. Every option is a `RetrievalConfig` field
(`src/rag_papers/retrieval/config.py`) and can be overridden per call.

## Generation and API (Phase 6)

`ResearchAssistant.ask` runs a LangGraph workflow: input validation, follow-up rewrite,
retrieval, evidence construction, generation, citation validation, and turn storage.
Conditional edges handle abstention and provider errors. Conversation history uses the
existing PostgreSQL store; graph checkpointing is not configured.

```bash
python -m pip install -e ".[retrieval,generation,api]"
# Claude needs ANTHROPIC_API_KEY in .env (git-ignored) or an `ant auth login` profile.
HF_HUB_OFFLINE=1 uvicorn rag_papers.api.app:app          # http://127.0.0.1:8000/docs
HF_HUB_OFFLINE=1 RAG_LLM=extractive uvicorn rag_papers.api.app:app   # offline stand-in, no model
curl -s localhost:8000/api/v1/ask -H "content-type: application/json" \
  -d '{"question": "How does DPO derive a training loss without a reward model?"}'
HF_HUB_OFFLINE=1 python scripts/evaluate_generation.py run --llm extractive
HF_HUB_OFFLINE=1 python scripts/evaluate_generation.py run --llm anthropic --confirm-cost  # billed
```

Answers come back as JSON with:
- `status`: answered, partial, insufficient, refused or error;
- `answer`;
- `claims`, each with its kind, citations and support;
- `citations`: paper, version, section, pages and page precision, chunk ids, and the
  supporting passage;
- `evidence`;
- `validation`.

Tasks: `qa`, `summary`, `methodology`, `findings`, `limitations`, `comparison`,
`synthesis`, `gaps`.

## Retrieval benchmark (Phase 2 experiment)

```bash
python -m pip install -e ".[retrieval-eval]"                            # benchmark-only deps
HF_HUB_DISABLE_XET=1 python scripts/benchmark_retrieval.py bm25
python scripts/benchmark_retrieval.py dense
python scripts/benchmark_retrieval.py rerank --limit 50
python scripts/report_retrieval_benchmark.py   # -> docs/experiments/RETRIEVAL_BENCHMARK.md
```

## Running checks

There is no question-answering application to run yet. The quality gates are:

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest
python scripts/check_repo_hygiene.py   # after `git add`; blocks secrets, PDFs, data, large files
```

## Project structure

```
.
├── src/rag_papers/          # Package: config, profiling/, evaluation/, db/, ingest/, index/
├── scripts/                 # CLIs: profiling, parser comparison, retrieval benchmark, hygiene
├── db/migrations/           # Versioned SQL schema (PostgreSQL + pgvector + pg_textsearch)
├── deploy/                  # Docker Compose + PostgreSQL image (pgvector, pg_textsearch)
├── docs/                    # DATASET_PROFILE.md, dataset/, experiments/, ingestion/ (reports)
├── tests/                   # pytest suite
├── data/                    # Git-ignored generated artifacts (only README tracked)
├── pyproject.toml           # Packaging, dependencies, ruff and pytest config
├── .env.example             # Environment variable template (no secrets)
├── README.md                # This file
├── PROJECT_STATE.md         # Current phase, status, and exact resume steps
├── CODE_UNDERSTANDING.md    # Technical explanation of the codebase
├── ARCHITECTURE.md          # Architecture, technology decisions, roadmap
└── Decisions.md             # Chronological engineering decision log
```

Directories for the API service and the frontend are added by roadmap
milestones M6 and M7.

## Contributing workflow

- One logical unit per commit, using [Conventional Commits](https://www.conventionalcommits.org/).
- Each commit updates `CODE_UNDERSTANDING.md` and adds a `Decisions.md` entry.
- Run all checks and the hygiene script before committing.
- Never commit `.env`, datasets, generated indexes, or model weights.
