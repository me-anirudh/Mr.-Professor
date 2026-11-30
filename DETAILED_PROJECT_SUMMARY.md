# Mr Proffessor: Detailed Project Summary

**Source review date:** 29 November 2026. **Distribution:** `mr-proffessor` 0.0.1. **Python namespace:** `rag_papers`. **API title/version:** `Mr Proffessor API` / 1.0.0.

This document describes the working tree reviewed on this date, including the LangGraph migration and project rename. The repository HEAD was `d36ae79`; the working tree contained uncommitted implementation changes, so HEAD alone does not reproduce this snapshot. No project source code was changed for this documentation task.

## Reading guide and evidence conventions

The source code and seven SQL migrations are authoritative. Existing architecture documents mix original plans with later implementation notes. This document reconciles those differences rather than treating every design statement as implemented.

- **Implemented:** directly present in executable source; testing limitations are stated separately.
- **Historical measurement:** recorded in committed evaluation artifacts, with the dataset and measurement scope stated. It is not a fresh benchmark or a production guarantee.
- **Planned:** described in the roadmap but absent from implementation.
- **Recommendation / inferred rationale:** engineering analysis from this review, not an assertion about the author's historical intentions.
- **Unverified:** executable support exists, but the corresponding external integration or environment was not exercised here.

Links to source include symbol names and snapshot line numbers. Line numbers will move as the repository changes. Private `.env` values, dependency directories, raw PDFs, generated caches, model weights, and build artifacts are not reproduced. Committed report summaries were inspected as evidence; their full generated data is not duplicated here.

### Contents

1. [Project overview](#1-project-overview)
2. [Technology stack](#2-technology-stack)
3. [System architecture](#3-system-architecture)
4. [Directory structure and module breakdown](#4-directory-structure-and-module-breakdown)
5. [End-to-end execution flows](#5-end-to-end-execution-flows)
6. [Core algorithms and implementation](#6-core-algorithms-and-implementation)
7. [Database and data management](#7-database-and-data-management)
8. [API and communication reference](#8-api-and-communication-reference)
9. [Engineering decisions and trade-offs](#9-engineering-decisions-and-trade-offs)
10. [Performance and optimization](#10-performance-and-optimization)
11. [Security, reliability, and fault tolerance](#11-security-reliability-and-fault-tolerance)
12. [Setup, testing, and deployment](#12-setup-testing-and-deployment)
13. [Scalability and production readiness](#13-scalability-and-production-readiness)
14. [Technical challenges](#14-technical-challenges)
15. [Technical knowledge map](#15-technical-knowledge-map)
16. [Critical evaluation and prioritized improvements](#16-critical-evaluation-and-prioritized-improvements)
17. [Interview-ready explanations](#17-interview-ready-explanations)
18. [Documentation reconciliation and uncertainties](#18-documentation-reconciliation-and-uncertainties)
19. [Final executive summary](#19-final-executive-summary)

## 1. Project overview

### 1.1 Non-technical explanation

Mr Proffessor helps someone ask questions about a specific collection of AI-safety research papers. It finds relevant passages, presents answers with references to the underlying papers and pages, and exposes the passages so a reader can inspect the evidence. It also supports paper summaries, comparisons, and follow-up questions within a conversation.

It is currently a Python backend and set of command-line tools. There is no implemented research-chat website. FastAPI's interactive API documentation is available when the backend can start, but that is an API explorer rather than the planned user interface.

### 1.2 Problem and motivation

The documented problem is research synthesis over a fixed, heterogeneous PDF corpus: answer technical questions while retaining terminology, numbers, paper attribution, and source locations. Ordinary PDF search finds literal strings but struggles with paraphrases and comparisons; an unconstrained language model can give plausible answers without evidence tied to these particular files.

The corpus adds practical difficulties: equations, multi-column layouts, poor PDF metadata, repeated headers, incomplete outlines, tables, and files whose ingested version differs from the latest registry version. The project responds with explicit extraction quality gates and provenance carried from PDF blocks to answer citations. This motivation is supported by the architecture requirements and measured dataset profile; no personal development story or user research beyond those documents can be established.

Sources: [ARCHITECTURE.md](ARCHITECTURE.md#L1), [docs/DATASET_PROFILE.md](docs/DATASET_PROFILE.md#L1), [extract_pdf (extract.py:281)](src/rag_papers/ingest/extract.py#L281), [validate (validate.py:66)](src/rag_papers/generation/validate.py#L66).

### 1.3 Technical overview

This is a retrieval-augmented generation (RAG) system with three operational workflows:

1. **Prepare the corpus:** discover PDFs, extract and normalize content, identify sections and content types, construct parent/child chunks, enrich metadata, and persist provenance.
2. **Build a searchable representation:** encode eligible child chunks with a pinned local sentence-transformer, store versioned vectors in PostgreSQL/pgvector, and build a per-set HNSW index. A separate local `bm25s` index supports lexical matching.
3. **Answer a request:** execute a LangGraph workflow that validates input, optionally rewrites a follow-up, runs task-specific retrieval plans, builds citation-ready evidence, calls an LLM client, validates citations and claim support, and optionally persists the conversation turn.

The distinguishing engineering work is the chain of provenance and validation. LangGraph controls the question-answering stages; it does not replace the project's retrieval algorithms, PDF parser, database, or Anthropic adapter.

### 1.4 Users, use cases, and scope

| User / scenario | Implemented support | Boundary |
|---|---|---|
| Researcher asks about a method or reported result | `qa`, `methodology`, `findings` tasks | Answers depend on retrieved excerpts, not the whole literature |
| Student or analyst compares papers | `comparison`, per-paper retrieval and attribution prompts | No independently verified comparison quality yet |
| Reader wants a summary | Four aspect queries scoped to one paper, plus optional focus query | Summary covers retrieved passages, not an exhaustive full-paper reading |
| Researcher explores limitations or gaps | `limitations`, `gaps`, distinct evidence/inference markers | Inferred gaps are model reasoning; novelty is not established |
| Developer evaluates retrieval or inspects provenance | Search CLI, API traces, ingestion inspection, benchmark scripts | Debug outputs are intended for trusted local use |
| User asks a dependent follow-up | Server-side conversations and standalone-query rewriting | No cross-conversation memory, accounts, or personalization |

The dataset is organized around modern arXiv identifiers. This is not a general upload-and-chat service: ingestion is a local CLI operation, PDF is the only supported ingestion type, and there is no upload endpoint, web crawler, arbitrary document connector, or autonomous web-research loop.

### 1.5 Alternatives and distinguishing choices

| Approach | What it offers | Limitation for this project / selected response |
|---|---|---|
| Manual reading and PDF keyword search | Direct access to sources | Expensive across many papers; project adds semantic retrieval and task plans |
| General LLM chat | Fluent explanations | No automatic binding to the ingested paper versions and parser pages |
| BM25-only search | Strong rare-term and exact-phrase matching | Weaker measured paraphrase behavior; combine with dense results |
| Dense-only search | Semantic similarity | Can miss identifiers and rare terms; fuse with BM25 |
| LangChain, LlamaIndex, Haystack RAG abstractions | Reusable integrations and pipelines | Earlier decision log preferred custom quality gates and citation handling; current workflow now uses LangGraph while preserving these components |
| Dedicated search/vector infrastructure | Independent scaling and richer operational features | Additional service boundary; current design consolidates relational data and vectors in PostgreSQL |

The observations about manual reading/general chat are inferred problem analysis. Framework alternatives and the original custom-pipeline decision are documented in [Decisions.md](Decisions.md#L1); the latest LangGraph adoption supersedes the earlier orchestration choice.

### 1.6 Current implementation status

| Capability | Status at review |
|---|---|
| Dataset forensics, registry enrichment, parser comparison | Implemented; committed results available |
| Incremental PDF ingestion, selective OCR path, tables, typed structure, provenance | Implemented; OCR dependencies are incomplete in the reviewed environment |
| Local CPU embeddings, cache, versioned sets, HNSW, activation/pruning | Implemented; prior full-corpus results recorded |
| Dense + BM25 retrieval, filtering, RRF, deduplication, diversity cap, context expansion | Implemented |
| Optional reranking, acronym expansion, comparison decomposition | Implemented; reranking and general enhancement defaults are off; comparison task explicitly enables decomposition when no papers are supplied |
| LangGraph question-answering orchestration | Implemented and covered by 16 graph/API tests |
| Native Claude citation adapter and refusal/error handling | Implemented; no fresh live Claude call or quality validation performed |
| Conversation persistence and inspection API | Implemented; no ownership/authentication model |
| Retrieval and structural generation evaluation | Implemented; labels are not an independent human gold set |
| React/TypeScript/Vite UI, PDF viewer/serving route, SSE responses | Planned, absent |
| LangGraph durable checkpoints, replay, human interrupts, agent tools | Not configured / not implemented |
| Auth, rate limiting, multi-tenant isolation, CI/CD, production monitoring | Absent in this repository |
| PostgreSQL 17 Docker deployment | Build/Compose scaffolding exists; deployment was not verified here |

Recorded corpus state: 212 processed papers, 6,343 pages, 28,000 child chunks, and 8,251 parent chunks. These are historical report values, not a live database inventory. See [docs/ingestion/INGESTION_REPORT.md](docs/ingestion/INGESTION_REPORT.md#L1).

## 2. Technology stack

Declared requirements are mostly lower-bounded ranges, not a lockfile. A version in deployment configuration or an embedding revision is a different kind of pin from a Python requirement range. Runtime behavior can vary with newly resolved dependencies.

### 2.1 Runtime, storage, and generation

| Technology | What it is / where used | Responsibility and suitability | Alternatives, advantages, limitations |
|---|---|---|---|
| Python `>=3.11,<3.13` | Language throughout `src/` and `scripts/` | Dataclasses, protocols, regex processing, SQL, ML and PDF integrations in one language | Go/Rust could strengthen resource control; Python fits the existing ML/PDF ecosystem but CPU work needs careful process/thread management. Python 3.11 is the reviewed test runtime |
| LangGraph `>=1.0,<2` | Graph workflow runtime in `generation/orchestrator.py` | Typed per-request state and explicit branch routing | Plain functions were the prior approach; Temporal or another durable engine would be a different operational choice. Current graph is synchronous and mostly linear, with no checkpointer, retries, or persistence supplied by LangGraph |
| FastAPI `>=0.115` | `api/app.py`, `api/models.py` | Versioned JSON API, validation integration, OpenAPI | Flask or Django possible. Fits typed request/response models; async framework does not make the synchronous locked pipeline concurrent |
| Uvicorn `>=0.30` | Documented ASGI launch command | Serves the FastAPI app | Other ASGI servers possible. No production process supervisor or API container is provided |
| Pydantic | Imported directly in API and answer schemas; obtained transitively from other declared packages | Validates request fields, forbids extra request properties, serializes response structures | Dataclasses plus manual validation possible. Direct use should have an explicit supported dependency range; current imports rely on dependency resolution |
| PostgreSQL | All persistent application data through `db/connection.py` and direct SQL | Transactions, foreign keys, JSONB, text search, corpus and conversations together | SQLite limits this vector/search design; separate document/vector databases add services. One store simplifies consistency, but becomes a shared resource and failure domain |
| psycopg 3 `>=3.2` with binary extra | DB helper, migration runner, ingestion/index/conversation writes | Bound SQL values, transactions, efficient `COPY` | SQLAlchemy/Alembic could add abstractions and migration tooling. Explicit SQL is inspectable, but connection lifecycle, query composition and concurrency remain application responsibilities |
| pgvector | Migration 0002 then 0006; `retrieval/dense.py` | Cosine vector storage and HNSW search alongside relational filters | FAISS/Qdrant/other vector stores could scale separately. Per-set indexes support model changes; selective filters need explicit handling and maintenance |
| `bm25s >=0.2`, PyStemmer `>=2.2`, NumPy `>=2` | `retrieval/lexical.py` | Runtime BM25 and research-aware stemming/tokenization | PostgreSQL FTS is implemented for comparison; pg_textsearch is deployed scaffolding. Local BM25 is portable and measured well, but loads a corpus-wide index and needs explicit refresh |
| sentence-transformers `>=3` / PyTorch | `index/embedder.py`, optional `retrieval/rerank.py` | CPU sentence embeddings and optional cross-encoder scores | Hosted embeddings/GPU serving could change cost and throughput. Local execution avoids passage-embedding API calls; model memory and cold start are material |
| `BAAI/bge-small-en-v1.5` | `index/config.py` pinned revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | Default 384-dimensional normalized CLS embeddings with 512-token configured limit | bge-base and Qwen3-Embedding-0.6B were measured. Small model selected by documented hybrid-quality/cost rules; this does not establish universal model superiority |
| Anthropic SDK `>=2.12` | `generation/llm.py` | Provider client, streaming collection, native citation conversion and typed errors | Another provider would require a compatible `LLMClient` plus citation mapping. Retaining the official client avoids changing the custom prompts/evidence format |
| Configured Claude model | Default string `claude-opus-5-5` in `config.py` / `GenerationConfig` | Intended hosted answer synthesis | This document confirms the configured identifier, not account access, external model availability, price, context size, or live compatibility |
| python-dotenv `>=1` | `config.py`, `_dotenv_key` in LLM adapter | Reads local configuration without storing API keys in settings dataclasses | Process environment or a secret manager can replace local files. Some runtime flags bypass this loader; see configuration caveats |

Confirmed reasoning for Python/FastAPI, PostgreSQL, model selection and prompt/citation choices is recorded in [ARCHITECTURE.md](ARCHITECTURE.md#L1) and [Decisions.md](Decisions.md#L1). Other suitability judgments in the table are inferred architectural analysis. LangGraph adoption and the name change were explicitly requested in the latest implementation work.

LangGraph installs supporting packages, including `langchain-core`, transitively in the reviewed environment. The application does not construct a LangChain retriever chain, LangChain model wrapper, or agent loop. It uses LangGraph's `StateGraph` and its own ordinary Python stages.

### 2.2 PDF processing, profiling, and developer tools

| Technology | Actual use | Benefits / limits / alternatives |
|---|---|---|
| PyMuPDF `>=2.1` | Primary PDF blocks/fonts/coordinates, plain text gate reference, table detection, synthetic test PDFs | Preserves needed geometry and native block order; difficult layouts and equations remain lossy. pypdf or other PDF engines are alternatives, with different geometry/extraction trade-offs |
| pypdf `>=7` | Fallback text extraction and inventory validity comparison | Independent fallback catches structured extraction loss; it lacks the same block/font provenance |
| RapidOCR | Lazy import inside `_ocr_blocks` | Selective image-page OCR; no direct `rapidocr` requirement is declared. Missing package/models cause recorded `ocr_failed` warnings and incomplete page text |
| ONNX Runtime / PyMuPDF layout modules | Conditional thread limiter for layout sessions | Reduces worker oversubscription. Imports/private module patching couple behavior to package internals; not a separate always-on project service |
| pymupdf4llm `>=2.1` | Parser comparison experiment | Markdown extraction comparison, not the production ingestion orchestrator |
| Docling `>=2`, `parser-eval` extra | Sampled parser experiment | Layout-aware alternative; earlier measurements found high CPU cost. Not the selected runtime parser |
| scikit-learn `>=1.5` | TF-IDF, KMeans, cosine silhouette in `profiling/domain.py` | Exploratory topic clusters; not semantic ground truth, not an online search dependency |
| defusedxml `>=0.7` | arXiv Atom parsing | Rejects unsafe XML entity behavior. The project does not use untrusted XML as executable input |
| certifi | Verified arXiv HTTPS CA bundle | Explicit certificate verification; network/cache failures still need handling |
| Hugging Face tooling / tokenizers | Local model download/cache and tokenizer loading | Pinned embedding model weights; ingestion tokenizer file itself is downloaded by model name without an explicit revision argument |
| pytest `>=8` | Unit, synthetic-PDF, DB integration, optional live-model tests | Broad scenario tests; no coverage percentage was measured; some module-wide skips hide pure tests when pgserver is absent |
| Ruff `>=0.6` | Lint and format configuration in `pyproject.toml` | Includes syntax/style, imports and security-oriented rules; does not replace runtime security review |
| `pgserver >=0.1.4` | Development DB helper and DB-test fixtures | Recorded PG16/pgvector0.6 test environment. Availability is environment-dependent; absent in the current test environment |
| HTTPX | FastAPI test client support | Local API contract testing; not an implemented outbound application integration |
| Docker Compose / custom Postgres image | `deploy/` | Reproducible database intent; only the DB service is packaged. No frontend/API Compose services |

Declared groups and imports: [pyproject.toml](pyproject.toml#L1), [_ocr_blocks (extract.py:161)](src/rag_papers/ingest/extract.py#L161), [cluster (domain.py:218)](src/rag_papers/profiling/domain.py#L218), [parse_feed (arxiv_meta.py:36)](src/rag_papers/profiling/arxiv_meta.py#L36). Licensing requirements for distributing PDF dependencies should be reviewed separately against the versions actually distributed; this source review is not a license-compliance determination.

## 3. System architecture

### 3.1 High-level components

```mermaid
flowchart TB
    PDFs["External read-only PDF dataset"] --> Discover["Ingestion CLI: discover + SHA-256"]
    Discover --> Workers["Worker processes: extract, classify, normalize, structure, chunk"]
    Arxiv["arXiv HTTPS API"] --> Registry["Cached Atom metadata"]
    Workers --> Writer["Main process: metadata + atomic document storage"]
    Registry --> Writer
    Writer --> PG[("PostgreSQL: corpus, provenance, vectors, conversations")]
    PG --> Indexer["Embedding CLI: validate inputs + content cache + CPU model"]
    Indexer --> PG
    PG --> Lexical["Local BM25 index + disk cache"]
    Client["CLI / HTTP client; frontend planned"] --> API["FastAPI JSON API + process lock"]
    API --> Graph["LangGraph question-answering workflow"]
    API --> Search["Retrieval-only path"]
    Graph --> Search
    Search --> PG
    Search --> Lexical
    Search --> Embedder["CPU query embedder"]
    Graph --> Provider["Anthropic SDK or extractive stand-in"]
    Provider --> Claude["Hosted Claude, when configured"]
    Graph --> Validate["Citation mapping + structural and lexical checks"]
    Validate --> PG
    Graph --> API
```

The arrows describe calls/data exchange; components are mostly modules within one Python process, not independently deployed microservices. PostgreSQL is a separate process. Ingestion worker processes are separate OS processes. arXiv and Anthropic are external network boundaries.

### 3.2 Architectural patterns and boundaries

- **Modular monolith with explicit data stages:** PDF processing, embeddings, retrieval, generation and API are separate packages. Direct SQL is the persistence layer; there is no ORM.
- **Workflow/state-machine orchestration:** LangGraph nodes return partial `AnswerState` updates. Conditional edges select normal versus early-finish paths.
- **Ports through structural protocols:** `Embedder` and `LLMClient` permit deterministic test doubles and provider substitution. The retrieval pipeline itself is dependency-injected without a formal retriever protocol class.
- **Content addressing:** file SHA-256 identifies source bytes; chunk content hashes detect text changes; exact model-input hashes key vector cache entries.
- **Versioned immutable model configuration:** an embedding-set identity prevents mixing vectors with incompatible dimensions/model settings. Runtime tuning is separated from vector identity.
- **Checkpointed batch writes:** ingestion commits each document; indexing commits each batch. These are application/DB checkpoints, distinct from LangGraph checkpoints.
- **Separate corpus and conversation state:** linked tables share one database, but a conversation never mutates research passages.

The code is not event-driven, distributed, or an autonomous agent system. No message broker, task queue, service mesh, cloud provisioning, or browser automation is part of the implemented architecture.

### 3.3 Actual LangGraph topology

```mermaid
flowchart TD
    START([START]) --> I[validate_input]
    I --> R[rewrite]
    R --> S[retrieve]
    S -->|candidates exist| E[build_evidence]
    S -->|no candidates: insufficient| F[finish]
    E -->|evidence accepted| G[generate]
    E -->|all retrieval calls weak and abstention enabled| F
    G -->|LLM response| V[validate_answer]
    G -->|no LLM or handled provider error| F
    V --> F
    F --> END([END])
```

`ResearchAssistant.__init__` compiles this graph once per assistant. `ask` calls `graph.invoke` with fresh inputs, an empty timings map and a monotonic start time. Connections and LLM clients remain on the assistant object rather than in graph state. There are no graph cycles, tool calls, parallel fan-outs, checkpointers, interrupt points or automatic node retries. Invalid input raises `InputError` rather than becoming an answer state.

The graph's normal run reaches `finish` once per invocation. This is not an exactly-once delivery guarantee: a caller retrying the entire HTTP request can create another billed call and stored turn. Durable graph execution would require explicit checkpoint configuration and idempotent side effects; the library's support alone does not provide that here. See [ResearchAssistant._build_graph (orchestrator.py:131)](src/rag_papers/generation/orchestrator.py#L131) and [LangGraph persistence documentation](https://docs.langchain.com/oss/python/langgraph/persistence).

### 3.4 Sync/async and concurrency model

| Operation | Actual behavior |
|---|---|
| Ingestion extraction | `ProcessPoolExecutor`, default up to eight processes; bounded in-flight window `2 * workers` |
| Ingestion DB writes | Main process, one document at a time |
| Embedding build | One caller process; length-sorted batches; underlying CPU model can use PyTorch threads |
| Dense and lexical retrieval | Sequential loops inside `RetrievalPipeline.search`, including subqueries |
| Task retrieval plans | Sequential `self.pipeline.search` calls, round-robin merge afterward |
| Graph execution | Synchronous `invoke`; graph nodes are normal synchronous Python methods |
| HTTP handlers | Synchronous `def` route handlers; async lifespan/middleware/error handlers |
| Anthropic streaming | SDK stream consumed to a final message inside the synchronous LLM method |
| HTTP response | One completed JSON response; no token/SSE stream |
| API DB/model access | Shared `threading.Lock`; one connection per process; generation holds the lock across provider I/O |

This favors predictable single-user behavior over throughput. An LLM call can block search, health and conversation operations waiting on the same lock. API framework concurrency and parallel retrieval in older diagrams should not be mistaken for implemented parallel pipeline execution.

## 4. Directory structure and module breakdown

### 4.1 Annotated project tree

```text
RAG/
|-- pyproject.toml                 # package metadata, extras, pytest and Ruff settings
|-- .env.example                   # non-secret configuration template
|-- README.md                      # setup and common commands; some stale text remains
|-- ARCHITECTURE.md                # original plans plus implementation/deviation notes
|-- Decisions.md                   # chronological engineering decision records
|-- PROJECT_STATE.md               # milestone memory and known limitations
|-- CODE_UNDERSTANDING.md          # existing implementation reference
|-- DETAILED_PROJECT_SUMMARY.md     # this reconciled source-based reference
|-- src/rag_papers/
|   |-- config.py                  # path/service settings and validation
|   |-- db/
|   |   |-- connection.py          # PostgreSQL URI / optional pgserver connection
|   |   `-- migrate.py             # checksummed, transactional SQL migrations
|   |-- profiling/
|   |   |-- inventory.py           # read-only file integrity and exact duplicates
|   |   |-- pdf_profile.py         # page/layout/content/quality measurements
|   |   |-- arxiv_meta.py          # cached, rate-spaced HTTPS registry fetches
|   |   |-- duplicates.py          # shingle overlap, boilerplate, outlier analysis
|   |   |-- domain.py              # terms, TF-IDF and inferred topic clusters
|   |   |-- extraction_eval.py     # parser comparison metrics
|   |   `-- report*.py             # committed summary/manifest/report generation
|   |-- ingest/
|   |   |-- __main__.py            # run/status/report/inspect/metadata CLI
|   |   |-- pipeline.py            # orchestration, worker pool, retries/checkpoints
|   |   |-- discover.py            # recursive discovery, type/ID/hash/duplicate status
|   |   |-- extract.py             # per-page extraction, fallback, OCR and tables
|   |   |-- classify.py            # margins/captions/equations/code/footnotes
|   |   |-- normalize.py           # targeted Unicode fixes and dehyphenation
|   |   |-- structure.py           # outline/canonical/heuristic section tree
|   |   |-- chunk.py               # units, splitting, parent/child packing
|   |   |-- metadata.py            # field-level provenance and source priorities
|   |   |-- store.py               # atomic writes and manual metadata corrections
|   |   `-- config.py/models.py/report.py
|   |-- index/
|   |   |-- __main__.py            # embed/status/verify/activate/prune CLI
|   |   |-- config.py              # model identity and runtime parameters
|   |   |-- embedder.py            # Embedder protocol + local sentence-transformer
|   |   |-- inputs.py              # model-input template, hashes, vector checks
|   |   |-- indexer.py             # cache restore, batch writes, HNSW, set lifecycle
|   |   `-- verify.py              # storage integrity and ANN/exact measurements
|   |-- retrieval/
|   |   |-- __main__.py            # search CLI with filters/trace options
|   |   |-- pipeline.py            # query-to-context execution and tracing
|   |   |-- query.py               # deterministic filters/intents/enhancements
|   |   |-- filters.py             # shared SQL FilterPlan
|   |   |-- dense.py               # active-set encoding and cosine search
|   |   |-- lexical.py             # tokenizer, local BM25 cache, PostgreSQL FTS
|   |   |-- fusion.py              # RRF, normalized fusion, dedupe and diversity cap
|   |   |-- rerank.py              # optional local cross-encoder
|   |   `-- context.py/config.py/types.py
|   |-- generation/
|   |   |-- orchestrator.py        # LangGraph, AnswerState, ResearchAssistant
|   |   |-- tasks.py               # task-specific retrieval calls and merge
|   |   |-- evidence.py            # passages, source IDs and page mapping
|   |   |-- prompts.py             # untrusted-evidence policy and task instructions
|   |   |-- llm.py                 # Anthropic adapter / extractive offline client
|   |   |-- answer.py              # text/citation spans -> claims
|   |   |-- validate.py            # structural citations and lexical claim support
|   |   `-- conversation.py/schema.py
|   |-- api/app.py                 # application factory, services and HTTP routes
|   |-- api/models.py              # bounded request schemas
|   `-- evaluation/                # retrieval metrics and query-set execution
|-- db/migrations/0001...0007.sql   # authoritative schema evolution
|-- deploy/docker-compose.yml      # database only, named volume, loopback binding
|-- deploy/postgres/Dockerfile      # pgvector base + checksum-verified pg_textsearch
|-- scripts/                       # profiling, comparisons, evaluation and audits
|-- tests/                         # synthetic PDFs, fakes, PostgreSQL and API tests
|-- eval/retrieval/dev_v1.jsonl     # 90 development queries and judgments
|-- eval/generation/questions_v1.jsonl # 29 structural generation cases
`-- docs/                          # committed dataset, ingestion and experiment evidence
```

Ignored `data/` contains generated runtime artifacts when available. Virtual environments, database data directories, caches and raw PDFs are not part of the source architecture.

### 4.2 Module contracts and interactions

| Module / important interface | Input -> output | Working and interactions | Failure behavior |
|---|---|---|---|
| `config.load_settings` | `.env` + process environment -> immutable `Settings` | Resolves dataset/data paths; guards read-only source separation | `SettingsError` for missing/invalid dataset, overlap or log level |
| `config.load_service_settings` | configuration -> `ServiceSettings` | DB URL, model names, effort and legacy retrieval parameters | Validates URL prefix, dimensions, integer ranges and related parameter bounds |
| `db.migrate.apply` | connection + migration directory -> applied/skipped names | Checksums applied SQL, detects extension availability, commits each migration | `MigrationError` for naming/checksum conflicts; failed SQL transaction rolls back |
| `profiling.inventory.discover` | dataset root -> `FileRecord[]` | File bytes, PDF validity through two parsers; later analysis feeds reports | Per-parser errors recorded; not all file I/O errors are caught here |
| `profiling.pdf_profile.profile_pdf` | file/id -> profile dictionary + marked plain text | Measures metadata, fonts, outlines, columns, signals and quality | Profiling driver records per-file exceptions and continues |
| `ingest.discover.discover` | root -> `SourceFile[]` | Sorted traversal, hashes, identifier resolution, exact duplicate groups | Returns statuses for unreadable, unsupported, unidentified, duplicate files |
| `ingest.pipeline.process_file` | source + config -> `ExtractedDocument` | Extract -> classify -> normalize -> structure -> chunk, without DB work | Permanent `ExtractionError`; other failures retried by `_worker` |
| `ingest.extract.extract_pdf` | source + `IngestConfig` -> pages/blocks/outline/warnings | PyMuPDF, fallback pypdf, selective OCR and tables | Fail whole encrypted/corrupt/empty PDF; keep partial content plus explicit warnings for recoverable page issues |
| `ingest.structure.build_structure` | blocks + body font -> section tree, mutated block assignments | Outline matching followed by canonical/heuristic headings | Warns on unmatched outlines/no headings/no references |
| `ingest.chunk.chunk_document` | structured document + chunk config/counter -> chunks + stats | Preserves section boundaries and block/page provenance | Splits oversize units; unavailable tokenizer becomes an explicit estimate |
| `ingest.metadata.extract_metadata` | document + optional registry -> `MetadataValue[]` | Retains source, confidence, and note per field | Missing fields remain absent; heuristic values explicitly labeled |
| `ingest.store.store_document` | extracted document + config -> stored counts | Writes documents/file, replaces same-file derived rows, retains manual metadata | Transaction rollback on failure; runner records failed source |
| `index.Embedder` | strings -> token counts / `float32[n,d]` vectors | Protocol used by model and test doubles | Typed mismatch/transient/rate-limit errors |
| `index.indexer.embed_chunks` | DB + embedder/config -> `IndexResult` | Validates inputs, restores cache, shares identical inputs, checkpoints batches | Per-chunk failure records; batch-to-single fallback isolates bad model inputs |
| `index.verify.check_storage` | DB + set id -> check list and `ok` | Coverage, stale text/file, norms, dimensions, relations and index checks | Used to gate readiness; informational issues do not fail all checks |
| `retrieval.QueryProcessor.process` | question + optional filters -> `Query` | Keeps original text and records parsed filters/intent/optional expansions | Unknown IDs/authors in text do not silently empty search |
| `retrieval.compile_filters` | `Filters` -> `FilterPlan` | Resolves allowed active files and a shared chunk predicate | Parameter-bound values; sparse metadata coverage reported |
| `retrieval.pipeline.search` | query/filter/config -> `RetrievalResult` | Sequential retrieval, fusion, hydrate, dedupe, optional rerank, cap, context | Infrastructure/model failures propagate; insufficient evidence is a flag rather than an exception |
| `generation.tasks.plan` / `merge` | task/question/papers -> calls -> merged candidates | Balances paper/aspect coverage by round-robin unique chunk selection | `TaskError` for incompatible paper arguments |
| `generation.evidence.build_evidence` | candidates -> `Evidence[]` | Fresh DB text/metadata, overlap removal, budget, source IDs and parser pages | Missing rows skipped; metadata/version absence disclosed |
| `generation.LLMClient.generate` | system/messages/limits -> `LLMResponse` | Adapter boundary preserves text-segment native citations | `LLMError(kind)` for handled provider conditions |
| `generation.answer.parse_answer` | response segments -> `ParsedAnswer` | Offset-based claim/citation attachment and line contract | Format errors recorded, not silently accepted as valid format |
| `generation.validate.validate` | parsed answer/evidence/DB -> claims, citations, summary | Structural checks plus lexical support heuristic | Rejects invalid citation objects, flags unsupported/uncited claims |
| `generation.ResearchAssistant.ask` | question/task/filter/conversation -> `AnswerOut` | Invokes graph and shared finish/storage path | `InputError`, early abstention, typed provider error answers |
| `api.create_app` | optional injected `Services` -> FastAPI app | Lifespan, lock, routes and problem responses | Request validation/known input errors -> 4xx; unexpected failures -> generic 500 |

Entry-point references: [main (__main__.py:192)](src/rag_papers/ingest/__main__.py#L192), [main (__main__.py:151)](src/rag_papers/index/__main__.py#L151), [main (__main__.py:51)](src/rag_papers/retrieval/__main__.py#L51), [create_app (app.py:100)](src/rag_papers/api/app.py#L100), [ResearchAssistant.ask (orchestrator.py:217)](src/rag_papers/generation/orchestrator.py#L217).

### 4.3 Data structures that connect the layers

`ExtractedDocument` aggregates `SourceFile`, `PageInfo`, `Block`, `Section`, `Chunk`, `MetadataValue`, and `IngestWarning`. These DB-independent dataclasses cross process boundaries during ingestion. A block's `doc_ordinal` is a document-local provenance coordinate, not a persistent database ID.

Search uses `Query`, immutable `Filters`, `FilterPlan`, `ScoredChunk`, `Candidate` and `RetrievalResult`. `ScoredChunk` is a stage ranking; a hydrated `Candidate` adds paper/text/provenance and all stage ranks/scores. Context expansion attaches extra data without replacing the hit's original score or text.

Generation uses `Evidence` and `Passage` to map retrieved content into citable provider blocks, `RawCitation`/`TextSegment`/`LLMResponse` to preserve native citation attachment, and `Claim`/`ParsedAnswer` before producing Pydantic `AnswerOut`, `CitationOut`, `ClaimOut` and `ValidationSummary`.

Sources: [src/rag_papers/ingest/models.py](src/rag_papers/ingest/models.py#L1), [src/rag_papers/retrieval/types.py](src/rag_papers/retrieval/types.py#L1), [src/rag_papers/generation/evidence.py](src/rag_papers/generation/evidence.py#L1), [src/rag_papers/generation/llm.py](src/rag_papers/generation/llm.py#L1), [src/rag_papers/generation/schema.py](src/rag_papers/generation/schema.py#L1).

## 5. End-to-end execution flows

### 5.1 Application startup and shutdown

Trigger: `uvicorn rag_papers.api.app:app`.

1. Python imports `api/app.py`. Its module-level `__getattr__("app")` lazily calls `create_app`; there is no eagerly assigned module-global `app` object.
2. FastAPI lifespan calls the default `build_services` factory unless tests/callers supply `Services` explicitly.
3. `build_services` loads **both** dataset paths and service settings. A valid external `DATASET_DIR` is therefore required even if all passages already exist in the database.
4. It opens one psycopg connection and enables autocommit. Startup does **not** apply schema migrations.
5. It constructs `RetrievalPipeline` with a BM25 cache directory and warms up its default components. Dense initialization reads the active embedding set, loads/verifies its local model, and captures its set identity. BM25 loads/builds a local corpus index.
6. `RAG_LLM`, taken from the actual process environment, selects Anthropic, `extractive`, or `none`. The Anthropic adapter can separately read an API key from `.env`.
7. It builds `GenerationConfig`, constructs the assistant/compiled graph, and returns `Services(conn, pipeline, assistant, lock, mode)`.
8. On normal shutdown, lifespan closes the internally created connection. Injected services are caller-owned. There is no comprehensive `try/finally` around every partial initialization step, so startup failure after opening resources has weaker cleanup guarantees.

The health endpoint cannot report a degraded service if startup never succeeds: absent active embeddings, missing model files, missing packages, or invalid dataset paths may fail warming before the application is available. Once running, health checks DB connectivity, presence of an active set and credential readiness; it does not verify a live LLM request.

Sources: [__getattr__ (app.py:440)](src/rag_papers/api/app.py#L440), [build_services (app.py:63)](src/rag_papers/api/app.py#L63), [create_app (app.py:100)](src/rag_papers/api/app.py#L100), [RetrievalPipeline.warm_up (pipeline.py:97)](src/rag_papers/retrieval/pipeline.py#L97).

### 5.2 Ingestion: source PDF to stored chunks

Trigger: `python -m rag_papers.ingest run` with optional `--only`, `--limit`, `--force`, `--workers`, `--config`, `--offline-metadata`, `--no-ocr`, `--no-tables`.

```mermaid
sequenceDiagram
    participant CLI as Ingestion CLI
    participant DB as PostgreSQL
    participant Files as Read-only dataset
    participant Registry as Cached registry / arXiv
    participant Pool as Worker process pool
    CLI->>DB: Apply migrations; start ingestion run
    CLI->>Files: Discover, inspect headers, SHA-256
    CLI->>DB: Read stored parser/chunker tags
    CLI->>DB: Record skipped/unchanged statuses
    CLI->>Registry: Load cached records; fetch missing unless offline
    loop Bounded in-flight document jobs
        CLI->>Pool: SourceFile + IngestConfig
        Pool->>Files: Extract pages, classify, normalize, structure, chunk
        Pool-->>CLI: ExtractedDocument or recorded failure
        CLI->>CLI: Resolve metadata with provenance
        CLI->>DB: Transaction: file + pages + sections + blocks + chunks + metadata
        DB-->>CLI: Commit document checkpoint
        CLI->>DB: Record source processed status
    end
    CLI->>DB: Finish run with succeeded/partial/failed and statistics
```

The runner commits any existing implicit transaction, switches the connection to autocommit and applies migrations before processing. This is deliberate: otherwise a supposed per-document transaction could only be a savepoint beneath an outer transaction, losing all work on interruption.

Discovery returns every relevant file with an explicit status. Exact duplicates are not processed twice; unreadable, unsupported and missing-ID files are recorded. Matching byte hash plus parser/chunker version tags makes a file `unchanged`; `--force` bypasses that check. Runtime worker/batch settings do not change output hashes, while output-affecting parser/chunker settings do.

The main process loads registry records once for queued document IDs. Workers perform all PDF/CPU stages without a DB connection. Extraction errors such as corrupt/encrypted/zero-page PDFs are permanent; generic processing errors retry with capped exponential delays. The worker pool uses up to `2 * workers` futures so a slow paper does not hold an entire batch idle.

For each successful result, the main process adds metadata, then stores it atomically. Same-file reprocessing deletes/recreates derived rows; a different file hash for the same paper deactivates the previous version. The old version's rows remain unless another operation removes them. Manual metadata survives reprocessing. Source status is recorded in a separate transaction after document storage, leaving a small crash window between durable content and its processed status.

Successful documents can contain warnings and failed quality gates: ingestion does not globally reject every imperfect page. A run can therefore be `succeeded` while content quality remains degraded in flagged regions. Source disappearance is not reconciled into automatic deletion/deactivation.

Sources: [run_ingestion (pipeline.py:87)](src/rag_papers/ingest/pipeline.py#L87), [_worker (pipeline.py:63)](src/rag_papers/ingest/pipeline.py#L63), [store_document (store.py:128)](src/rag_papers/ingest/store.py#L128).

### 5.3 Embedding: stored chunks to active vector set

Trigger: `python -m rag_papers.index embed --activate`.

1. The CLI loads the configured model name/dimensions and default pinned revision, creates the embedder, opens an autocommit connection and applies migrations.
2. `ensure_set` hashes the vector-identity settings; it reuses or creates a `building` set. Indexing a retired set is refused unless it is explicitly reactivated.
3. `_candidates` selects active-file child chunks without a row in this set. By default deterministic `invalid_input` and `too_long` failures are skipped; `--retry-failed` includes them.
4. Text presence, stored content hash and token count are validated. `build_input` adds the resolved title and section path. Exact model-token counts include special tokens; overlong inputs are recorded rather than intentionally truncated by the indexer.
5. Matching `(set, exact-input SHA-256)` cache entries restore vectors in groups of up to 1,000 chunks. New identical inputs share one model inference result.
6. Remaining distinct inputs are sorted by length and encoded in batches, default 16. Vector shape, finite values, nonzero norms and normalization tolerance are checked.
7. Batch failures can fall back to individual inputs. Successful vectors enter the cache and `chunk_embeddings` in one transaction; failures enter `embedding_failures`. Completed batches survive interruption.
8. For a full selection, the CLI checks storage, creates the partial per-set HNSW index, finalizes readiness and optionally activates. `--only`/`--limit` skips final index/validation/activation steps.
9. Activation locks the target set, requires validated readiness or retirement and an existing index, retires the previous active set, and activates the new one in one transaction. Old vectors remain until explicit pruning.

Example: force-reprocessing a PDF regenerates chunk IDs and cascades its old chunk-vector rows away. If reconstructed `title + path + text` strings are unchanged, the vector cache can attach their existing vectors to the new chunk IDs. Changing the embedding model/config creates a different set and cannot reuse another set's vectors as if compatible.

Sources: [cmd_embed (__main__.py:48)](src/rag_papers/index/__main__.py#L48), [embed_chunks (indexer.py:272)](src/rag_papers/index/indexer.py#L272), [activate_set (indexer.py:456)](src/rag_papers/index/indexer.py#L456), [build_input (inputs.py:17)](src/rag_papers/index/inputs.py#L17).

### 5.4 Question answering and conversation persistence

Example request, assuming an indexed corpus:

```http
POST /api/v1/ask
Content-Type: application/json

{"question":"What loss does direct preference optimization use?","task":"qa"}
```

The example demonstrates the request contract, not a guaranteed answer for an arbitrary database.

```mermaid
sequenceDiagram
    participant U as HTTP client
    participant A as FastAPI
    participant G as LangGraph assistant
    participant R as Retrieval pipeline
    participant D as PostgreSQL / BM25
    participant L as LLM client
    U->>A: Question, task, filters, optional conversation id
    A->>A: Pydantic validation; acquire shared lock
    A->>G: ask -> graph.invoke
    G->>D: Validate paper/conversation IDs; load history
    opt Dependent follow-up
        G->>L: Rewrite into standalone retrieval question
        L-->>G: One-line rewrite or handled error
    end
    G->>R: Execute task retrieval calls
    R->>D: Dense + lexical search, filters, hydrate, context
    D-->>G: Candidates and stage diagnostics
    alt No evidence or all retrieval weak with abstention enabled
        G->>G: Construct insufficient answer
    else Evidence accepted
        G->>D: Build passages with parser-page provenance
        G->>L: System + plain history + search_result blocks + original question
        L-->>G: Native cited text segments / error
        G->>D: Validate citation membership and page ranges
        G->>G: Classify claims, support scores, statuses and warnings
    end
    opt Conversation supplied
        G->>D: Atomic user + assistant + citations + retrieval trace
    end
    G-->>A: AnswerOut
    A-->>U: Completed JSON and x-request-id
```

Detailed control flow:

1. Request schemas bound the question and collection lengths and reject extra properties. `_check` collapses whitespace, checks task/name/length, verifies requested papers and conversation existence. Blank questions are accepted only for `summary`, becoming `Summarise this paper.` while preserving the fact that no focus question was asked.
2. Existing conversation history is loaded from messages, last six question/answer pairs by default. Only dependent follow-ups are rewritten; independent questions do not inherit old topics for retrieval.
3. The task planner creates one or more retrieval calls. These are executed sequentially and merged without duplicate chunk IDs. `TaskError` becomes `InputError("invalid_task_arguments")`.
4. If no candidates remain, construct `status="insufficient"`, warning `no_evidence_retrieved`, and finish without the answer-model call. A dependent rewrite may already have called the model.
5. Build evidence from fresh database rows. If every retrieval call was weak and `abstain_on_weak_retrieval=True`, return insufficient with evidence and `weak_retrieval_abstained`.
6. If there is no LLM object, return `error` with evidence and `llm_unavailable`. Otherwise create the prompt with fresh evidence and the **original** question. Search uses the standalone rewrite; generation retains the user's exact normalized question.
7. Handled provider errors produce `status="error"`, evidence and a warning such as `llm_timeout`. A successful message is parsed into claim units, checked against evidence/DB, and assigned status/warnings.
8. Native refusal overrides status to `refused`; `max_tokens` adds `answer_truncated`. Missing status becomes `partial` if there are valid citations, otherwise `insufficient`. Any `answered`/`partial` reply with zero valid citations is downgraded to `insufficient`.
9. `finish` attaches timings, optionally writes the turn and logs counts plus a truncated question hash. Without a conversation ID, an answer and its trace are returned but not stored as conversation records.

Two important response semantics: a handled LLM failure is normally **HTTP 200 with `status="error"`**, and `status="answered"` does not imply `validation.grounded=True`. Unsupported or uncited sentences can remain in the answer body with warnings if another citation is valid.

### 5.5 Task plans

| Task | Actual retrieval behavior |
|---|---|
| `qa` | One question query; explicit paper IDs become filters |
| `summary` | Requires exactly one paper; overview query restricted to abstract sections, plus method, results, limitations queries; optional focused question is prepended; no per-paper cap |
| `methodology`, `findings` | One call per named paper without a diversity cap; otherwise one question query |
| `limitations` | As above, plus a query restricted by section-path substring `limitation` |
| `comparison` | One call per named paper when at least two supplied; with no paper IDs, one query with rule-based comparison decomposition enabled |
| `synthesis` | One question query with normal diversity settings; no additional autonomous synthesis search |
| `gaps` | Original query, a limitations/future-work expanded query, and a limitation-section query |

The answer evidence target is `GenerationConfig.k=12`; retrieval-only defaults to 10 results. At `k=12`, summary aspects request at least three results each. `merge` balances these lists by chunk rank, not by a globally calibrated relevance score. Named paper IDs intersect conflicting `filters.arxiv_ids`; an empty intersection is a task error.

Source: [plan (tasks.py:44)](src/rag_papers/generation/tasks.py#L44), [merge (tasks.py:119)](src/rag_papers/generation/tasks.py#L119).

### 5.6 Profiling and evaluation flows

`scripts/profile_dataset.py all` executes inventory -> per-PDF profile -> registry -> duplicate/outlier analysis -> domain analysis -> reports. Full text stays in ignored output directories; committed reports contain hashes, summaries, provenance prefixes and limited snippets.

`scripts/compare_parsers.py` samples eight risk-factor papers, up to 40 pages per paper, comparing plain/coordinate-sorted PyMuPDF, pypdf, pymupdf4llm and Docling. Outline text/order, geometric paragraph openings, fragmentation and table/placeholder signals are metrics, not a human-complete transcription ground truth.

`scripts/evaluate_retrieval.py` runs selected configurations on development and silver queries, writes per-query outputs under `DATA_DIR/eval/retrieval`, and appends summaries under `docs/experiments`. It clears query-vector memoization between configurations/sets. Current reruns inherit today's defaults as well as named overrides, which may differ from historical pre-tuning runs.

`scripts/evaluate_generation.py` runs 29 task cases, optionally with conversations, records statuses/claim support and independently rechecks shown citation text/pages/source versions. `--llm anthropic` requires credentials and `--confirm-cost`. This documentation review did not run that billed evaluation. The extractive mode exercises the pipeline but does not measure LLM answer quality.

## 6. Core algorithms and implementation

Complexities below are architectural estimates from the loops and data structures, not measured timings. Let `F` be files, `B` blocks in a document, `S` sections, `N` indexed child chunks, `D` embedding dimensions, `M` distinct fused candidates, and `K` requested results.

### 6.1 File identity and incremental processing

SHA-256 is streamed over file bytes in 1 MiB blocks. Sorted recursive traversal makes duplicate selection deterministic; the first identified supported copy becomes canonical. Unsupported signatures are distinguished from misleading extensions. Discovery hashes all encountered files even on an unchanged run, so it avoids expensive parsing rather than eliminating all I/O.

File identity plus parser/chunker tags determines reprocessing. Tags combine semantic version constants (`1.0.2`) with a 12-hex-character hash of relevant configuration. The chunker/parser outputs are expected to be stable for that identity, but dependency versions, unpinned tokenizer resources and upstream model behavior are not fully captured by these tags.

Cost: `O(total source bytes + F log F)` for hashing/sorted traversal at a high level, with bounded hash-buffer memory and `O(F)` metadata. Incremental DB lookup cost is additional. The source directory is opened for reading; the policy is enforced by path validation, not OS-level read-only mounts.

Source: [sha256_file (inventory.py:66)](src/rag_papers/profiling/inventory.py#L66), [discover (discover.py:30)](src/rag_papers/ingest/discover.py#L30), [IngestConfig (config.py:47)](src/rag_papers/ingest/config.py#L47).

### 6.2 Per-page extraction and quality gates

For each PDF page, PyMuPDF produces plain reference text and structured blocks in native extraction order. Blocks retain coordinates, dominant character-weighted font size, bold/italic proportions, math/monospace ratios and rotation signals.

Configured defaults:

\[
r_{structure}=\frac{\text{nonspace structured chars}}{\text{nonspace plain chars}},
\qquad r_{single}=\frac{\text{nonempty lines of length 1}}{\text{nonempty lines}}.
\]

A text page should have `r_structure >= 0.5`, `r_single <= 0.5`, and garbage ratio `<=0.01`. Actual fallback is triggered by structured loss or fragmentation. Candidate fallback texts are ranked by **lowest single-character-line ratio, then highest nonspace character count**; pypdf is not automatically preferred. High garbage alone marks failure and warns while preserving extracted symbols; it does not necessarily trigger fallback.

A page with fewer than 50 nonspace plain characters is classified as image-only when image coverage is at least **0.1**, otherwise blank/minimal. Image coverage sums clipped image rectangle areas and caps at one; overlapping images are not unioned geometrically. OCR is selective, default 150 DPI, and appends novel recognized lines while retaining the small existing text layer. OCR coordinates are scaled back by `72 / DPI` to PDF points and sorted roughly by row then x position.

Captioned table pages on the structured extraction path invoke `find_tables`. Tables must have at least two rows and columns. Cell text is reconstructed by testing word-center inclusion in rectangles, because native cell extraction can lose spaces. A Markdown table plus linear text metadata is stored; blocks covered by at least 60% table overlap become `table_cell`, retained in provenance but excluded from normal chunks.

Limitations: no equation image-to-LaTeX reconstruction, no comprehensive visual figure understanding, no automatic table search on uncaptioned pages, no reading-order reconstruction beyond the selected native/fallback behavior, and no page-level quarantine that stops all degraded text entering the corpus. Fallback-reader construction can itself fail outside the per-page extraction call's inner catch, causing document-level retries/failure.

PDF parser and model internals dominate cost. The application additionally scans extracted content and can test each word against many table cells, approximately `O(cells * page_words)` in `_words_in` usage. OCR raster memory grows with page pixel area, hence approximately with `DPI²` for fixed dimensions.

Source: [extract_pdf (extract.py:281)](src/rag_papers/ingest/extract.py#L281), [_apply_tables (extract.py:223)](src/rag_papers/ingest/extract.py#L223), [_ocr_blocks (extract.py:161)](src/rag_papers/ingest/extract.py#L161).

### 6.3 Content classification and text normalization

`classify_blocks` only reclassifies paragraph blocks. It identifies repeating headers/footers in the outer 8% of page height, with digit-normalized patterns seen on at least `max(3, 0.3 * pages)` distinct pages. Bare page numbers use a wider 12% margin. Adjacent identical blocks on a page can become duplicates. Caption regexes, math/monospace font ratios and font/position heuristics detect equations, code and footnotes.

Normalization preserves raw text and writes separate clean text. It replaces selected ligatures, composes detached diacritics, removes invisible/control characters and normalizes to **NFC**. It deliberately avoids general NFKC compatibility folding that can rewrite mathematical notation and superscripts. Equations/code/tables retain line structure; ordinary prose is joined.

Dehyphenation builds a vocabulary of unbroken word forms within the same document. For a line-final hyphen followed by lowercase text, it compares observed joined and hyphenated token frequencies; existing compounds such as `state-of-` + `the-art` favor keeping the hyphen. Unknown ordinary split words favor dropping a typographic hyphen. This is contextual spelling recovery, not a universal language model.

Cost is approximately linear in text length for scanning and dictionary lookups, although repeated immutable string concatenation can make pathological very long blocks more expensive. Classification errors can remove meaningful near-margin text; raw text and warnings permit inspection but do not automatically correct it.

Sources: [classify_blocks (classify.py:39)](src/rag_papers/ingest/classify.py#L39), [normalize_document (normalize.py:99)](src/rag_papers/ingest/normalize.py#L99), [_keep_hyphen (normalize.py:60)](src/rag_papers/ingest/normalize.py#L60).

### 6.4 Section hierarchy reconstruction

Outline titles are normalized and matched in document order to candidate blocks on the indicated page or next page. Matching uses exact equality, near-prefix matching or `difflib.SequenceMatcher`; acceptance threshold is 0.85, and strong 0.95 matches stop searching another page. Fallback text blocks can first be split at outline-title lines.

If fewer than half the usable outline entries match, outline assignments are reverted and font/numbering heuristics run. Candidate headings must satisfy word/length/alphabetic/style tests; arabic, roman and letter numbering determine depth. Canonical standalone headings such as References or checklist titles can be added independently. A stack attaches sections to the nearest lower-level ancestor. Section types use heading meaning, parent type and document position; after a references region, later sections tend to become appendices.

This is heuristic document parsing: bibliography detection is not guaranteed, title/heading styles can be ambiguous, and page ranges are parser positions rather than printed article page labels. Matching cost can approach `O(outline_entries * candidate_blocks * string_comparison_cost)`; section-tree assembly itself is linear after headings are identified.

Source: [build_structure (structure.py:274)](src/rag_papers/ingest/structure.py#L274), [_match_outline (structure.py:140)](src/rag_papers/ingest/structure.py#L140).

### 6.5 Structure-aware parent/child chunking

The chunker operates separately within each section:

1. Collect nonempty eligible blocks. Skip headings, margins, stamps, duplicate/empty blocks and table cells.
2. Create units: prose, table+adjacent caption, standalone captions, OCR lines and special text. Equations append to the preceding text unit when possible, retaining their block IDs.
3. Count tokens using the embedding tokenizer when available. The explicit fallback is `ceil(words * 1.35)` and changes the counter's reported name.
4. Split units exceeding 400 tokens. Prose splits at sentence boundaries with abbreviation guards; the default overlap is zero. Overlong sentences fall back to word packing, and pathological long words can be cut by characters. Tables split by rows with repeated caption/header; excessively large headers/rows fall back to linearized word packing.
5. Pack section units into parent windows around a 1,500-token budget and child text groups around 300 tokens. Tables/captions/OCR are emitted as separate typed children. A trailing group below 40 tokens may merge with the prior compatible sibling if the 400-token ceiling permits.
6. Store parent relationships, section path, token count, source block ordinals, page range, split metadata and `partial_blocks` for partially included source blocks.

The 300/400/0 defaults were selected on 20 representative papers: 400/480 configurations exceeded the 512-token embedding-input limit after metadata prefixes in one measured case, despite fewer split paragraphs. This explains choosing a smaller ceiling rather than the largest chunks.

Parent limits use summed unit counts during packing; exact separators/tokenization can differ from such sums. The later indexer validates the final prefixed input with the actual model tokenizer. When ingestion falls back to estimated counts, its nominal token ceiling is not an exact model guarantee. Character splitting of a pathological token run is heuristic and should be checked by the final tokenizer.

Cost: `_units_for_section` rescans all document blocks for each section, yielding an `O(S * B)` grouping component. Repeated token counting of accumulating strings and repeated sums over groups/windows add work beyond a simple one-pass splitter. A pre-indexed block-by-section map and incremental token bookkeeping are potential optimizations.

Sources: [chunk_document (chunk.py:315)](src/rag_papers/ingest/chunk.py#L315), [_split_unit (chunk.py:219)](src/rag_papers/ingest/chunk.py#L219), [_split_table (chunk.py:266)](src/rag_papers/ingest/chunk.py#L266), [docs/experiments/CHUNKING_EXPERIMENT.md](docs/experiments/CHUNKING_EXPERIMENT.md#L1).

### 6.6 Metadata reconciliation

Every metadata value stores `(paper, field, source, value, confidence, note)`. Source precedence is:

```text
manual > arxiv_registry > pdf_info > pdf_text > derived
```

`document_metadata_resolved` uses `DISTINCT ON (arxiv_id, field)` with this priority. Registry title/authors/categories are separated from PDF-title/font heuristics, keyword lines, DOI regexes and year derived from the arXiv ID. Confidence describes extraction provenance, not independent proof that a scientific claim is true.

The latest registry version is not the ingested PDF version: the latter is extracted from a PDF margin stamp into `document_files.ingested_version`, and may be null. Citation source IDs use that file version rather than relabeling old bytes as the latest paper. Registry abstracts and other metadata may still describe the latest version, which is a disclosed limitation.

Manual values survive reprocessing. The CLI accepts arbitrary JSON values for allowed fields, with limited semantic type checking; malformed metadata can later fail casts or expected array operations. Some registry-absent reprocessing also replaces denormalized `documents` metadata with nulls rather than preserving an earlier registry snapshot.

Sources: [extract_metadata (metadata.py:80)](src/rag_papers/ingest/metadata.py#L80), [set_manual_metadata (store.py:326)](src/rag_papers/ingest/store.py#L326), [db/migrations/0004_ingestion_pipeline.sql](db/migrations/0004_ingestion_pipeline.sql#L1).

### 6.7 Vector identity, caching, and validation

An embedding identity includes model name/revision, dimensions, distance, normalized flag, pooling, maximum input tokens, input-template name and query instruction. Runtime batch size, retry delay, threading and HNSW tuning are excluded from that identity because they are intended not to change vector meaning.

Passage input format is `title + " > " + section_path + blank line + text` conceptually; actual code uses the Unicode separator `\u203a`. A query instead receives the active set's query instruction prefix. Query and passage formatting are intentionally asymmetric for the selected model.

With normalized vectors, cosine ranking can be expressed as:

\[
\operatorname{sim}(q,x)=1-\operatorname{cosineDistance}(q,x)
=\frac{q\cdot x}{\|q\|\|x\|}.
\]

The indexer verifies shape `(batch_size, dimensions)`, finite values, nonzero norm and norm deviation no greater than `1e-3` when normalization is required. Wrong vectors never intentionally enter successful rows. Storage checks additionally catch stale text/file references and malformed relationships.

Cache keys are `(embedding_set_id, SHA256(exact model input))`, so identical strings within a set share computation and same-file reprocessing can reuse vectors. Existing chunk vectors are not automatically recomputed simply because a resolved title changes: candidate selection only finds missing vector rows, and current stale checks compare chunk text/file, not a freshly rebuilt full input. Metadata-driven reindex invalidation is therefore incomplete.

Space is `O(ND)` for vectors, plus another content-addressed vector cache and HNSW storage. Length sorting is `O(U log U)` for `U` distinct new inputs. The build currently materializes candidate rows/model strings in memory rather than streaming the entire corpus.

Sources: [EmbeddingConfig (config.py:41)](src/rag_papers/index/config.py#L41), [check_vectors (inputs.py:37)](src/rag_papers/index/inputs.py#L37), [embed_chunks (indexer.py:272)](src/rag_papers/index/indexer.py#L272).

### 6.8 Dense search and selective-filter recovery

`DenseRetriever` captures the active set at initialization and refuses a model/revision/dimension mismatch. Query vectors are memoized by exact text; the dictionary clears wholesale at 4,096 entries rather than acting as an LRU.

Paper/metadata filters resolve to allowed active file hashes. Up to 25 allowed files selects an exact cosine search with an indexed file predicate. Broad search uses HNSW with `hnsw.ef_search=max(configured_ef, requested_k)`, default 200. If fewer than `k` rows return, the query is rerun as an exact search. This also occurs for an unfiltered query with fewer available matches; it is not exclusively a filtered-query recovery path.

Exact execution disables index scans transaction-locally. Broad search does not configure iterative HNSW scanning, even though the packaged pgvector version supports it. Exact fallback repairs missing result counts, not every possible ANN recall error: receiving `k` results does not prove they are the exact top `k`.

Exact similarity is approximately `O(N_filtered * D)` plus top-K ordering. HNSW is a library/database-managed approximate graph search whose practical cost depends on `ef_search`, data distribution and filtering; there is no guaranteed project-level logarithmic worst-case bound. Its memory/build cost is traded for lower measured query latency. The current retriever does not automatically refresh its active-set snapshot after another process activates a new set.

Source: [DenseRetriever (dense.py:42)](src/rag_papers/retrieval/dense.py#L42), [pgvector filtering and iterative scans](https://github.com/pgvector/pgvector).

### 6.9 Research-aware lexical search

The `research/v1` tokenizer case-folds Unicode word-like tokens with internal joiners. It retains identifiers such as `GPT-4`, `Llama-2-7b`, `x_t` and `3.5`, while also indexing joined-token parts. English stopwords are removed. Alphabetic tokens may be Snowball-stemmed; tokens containing digits/joiners are kept intact.

`BM25Index` indexes non-parent chunks of active files, including chunks later excluded by filters. It uses title and section path by default. The selected library is called with its default BM25 configuration; source comments record Lucene-style defaults `k1=1.5`, `b=0.75`. Conceptually BM25 weights a term by rarity, saturating frequency and document-length normalization:

\[
\operatorname{score}(q,d)=\sum_{t\in q}\operatorname{IDF}(t)
\frac{f(t,d)(k_1+1)}{f(t,d)+k_1(1-b+b|d|/\operatorname{avgdl})}.
\]

The exact IDF/score implementation is delegated to the installed `bm25s` release; this formula is explanatory rather than a separate handwritten project implementation.

At query time, unknown-vocabulary terms are dropped, scores are computed for the corpus, disallowed rows are zeroed, and only positive scores survive. `argpartition` selects the top K, then scores/IDs determine final order. Exact equality at the partition boundary can still make selection among tied excluded-boundary candidates depend on partition behavior.

Default exclusions can use cached NumPy masks; more complex predicates fetch allowed chunk IDs from SQL. Score-array handling and masking use `O(N)` memory/work, plus library posting-list work, and final ordering roughly `O(K log K)`. The system does not ask the PostgreSQL BM25 extension to score these queries.

The disk cache fingerprint combines active chunk IDs/content hashes, resolved titles and tokenizer/title settings. It avoids rebuilding at process startup when unchanged. Once the object is loaded, corpus updates do not trigger automatic refresh. A section-path-only in-place edit is not explicitly part of the fingerprint, although normal reingestion generates new chunk IDs.

FTS comparison uses PostgreSQL `plainto_tsquery`, replaces conjunctions with OR, searches generated `tsv` through GIN and ranks with `ts_rank_cd`. It is neither a BM25 implementation nor a full IDF-aware substitute.

Sources: [Tokenizer (lexical.py:44)](src/rag_papers/retrieval/lexical.py#L44), [BM25Index (lexical.py:152)](src/rag_papers/retrieval/lexical.py#L152), [BM25Retriever.search (lexical.py:279)](src/rag_papers/retrieval/lexical.py#L279), [FTSRetriever.search (lexical.py:306)](src/rag_papers/retrieval/lexical.py#L306).

### 6.10 Query processing and shared filters

Question processing is deterministic until the optional conversation rewrite layer. Patterns recognize modern arXiv IDs, explicit years/ranges and capitalized author forms. Known IDs and author surnames are checked against the corpus before automatically applying them. Caller-supplied corresponding filters take priority. `after` currently uses the same inclusive lower-bound interpretation as `since`/`from`; `before Y` becomes upper bound `Y-1`.

Intent classification is ordered regex matching, not learned classification. It can label method/results/limitation/comparison/list/definition, with author/paper-lookup refinements. Optional acronym expansions are mined from repeated `long form (ACR)` definitions, matching initials backward while skipping connector words and accepting at least two occurrences with a majority expansion. They affect the lexical query. Optional comparison decomposition recognizes a few syntactic A-vs-B forms and retrieves original plus subqueries.

`compile_filters` applies paper-level conditions to resolved metadata and chunk-level conditions to the same `chunks` alias for both retrievers. Fields combine with AND; members of a list generally combine with OR. Missing metadata cannot satisfy a filter, and active-paper coverage is reported. SQL values use parameters; literal LIKE `%`, `_` and backslashes are escaped.

The parser is narrow by design: it does not understand arbitrary semantic date ranges, full person-name disambiguation, or all comparison phrasings. Reversed year bounds are not cross-validated. `max_per_paper=0` disables the result cap. A paper-specific ordinary QA query can otherwise still inherit cap 2; summary and named-paper multi-paper task plans explicitly disable it.

Sources: [QueryProcessor.process (query.py:144)](src/rag_papers/retrieval/query.py#L144), [compile_filters (filters.py:56)](src/rag_papers/retrieval/filters.py#L56).

### 6.11 Fusion, deduplication, reranking and diversity

Dense and BM25 scores have incompatible scales. Weighted reciprocal rank fusion adds only rank-derived contributions:

\[
\operatorname{RRF}(c)=\sum_i\frac{w_i}{60+\operatorname{rank}_i(c)}.
\]

Equal weights and constant 60 are defaults. Ties resolve by best single-list rank then chunk ID. The alternative min-max fusion normalizes each returned score list, assigning 1 to all entries if its score range is zero; this can amplify list-specific calibration effects.

The pipeline hydrates at most 150 fused candidates. Exact duplicate text hashes collapse to the first ranked copy, recording duplicate IDs. This deduplication can also collapse identical text across papers, trading repeated content for some attribution/diversity loss. Optional cross-encoder reranking scores question/text pairs for the first 30 candidates, preserves previous scores and leaves the untouched tail afterward. It is disabled by default because measured quality/latency rules were not met.

A simple cap, default two chunks per paper, promotes breadth after reranking. It is not maximal marginal relevance (MMR), an embedding-diversity optimization, or a guarantee that all relevant papers appear. Final results then take the first K.

Fusion is `O(sum(list_lengths) + M log M)` time and `O(M)` memory. Hash dedupe/capping are expected `O(M)`. Reranking is model inference over at most the configured depth and often dominates retrieval latency when enabled.

Source: [src/rag_papers/retrieval/fusion.py](src/rag_papers/retrieval/fusion.py#L1), [RetrievalPipeline.search (pipeline.py:108)](src/rag_papers/retrieval/pipeline.py#L108), [CrossEncoderReranker.rerank (rerank.py:43)](src/rag_papers/retrieval/rerank.py#L43).

### 6.12 Context expansion, evidence budgeting and source mapping

Neighbor expansion loads a hit's section child chunks in document order, includes the hit, then alternates preceding/following neighbors up to window 1 while remaining near a per-result 1,200-token context budget. The hit itself is retained even if it is larger. Parent expansion uses the parent if it fits, otherwise falls back to neighbors. Section boundaries are never intentionally crossed. Overlap is recorded as `shared_with`.

`build_evidence` plans unique context chunk IDs, ensures the hit is included, and skips a hit already covered by another unit. It reads fresh chunk rows, source blocks, metadata and file versions. Overlap is removed by ID, not by semantic similarity. A later evidence unit that exceeds the answer budget may shrink to its hit only; if still too large, iteration stops rather than scanning all lower-ranked units for a smaller fit. **The first unit is always kept**, so the nominal 12,000-token budget is soft.

The budget uses stored embedding-tokenizer counts, not Claude token counts. It excludes system prompt, metadata wrapper, question and history, so it is not a complete hosted-model context admission check. A planning pass marks chunks used before budgeting; dropped context may therefore reduce opportunities for later evidence reuse.

Paragraphs map to source blocks by whitespace-normalized containment/equality, scanning block ordinals forward. A matching block yields `page_precision="block"`; otherwise the chunk's page range is retained and labeled `chunk`. Paragraphs over 700 characters are split on sentence boundaries when available; a single long sentence is not guaranteed to shrink below 700 characters.

`E1`, `E2`, etc. are answer-local reference IDs. `arxiv:<id>v<ingested_version>#chunk=<hit_id>` identifies the source. This ID is stable for the current stored chunk, not a permanent external identifier across forced reingestion, because derived chunk IDs can be regenerated. A versionless file produces a versionless source ID and `file_version` in missing metadata.

Neighbor expansion can issue one section query per result; overlap comparison is roughly `O(K²)` set-intersection work. Evidence building batches chunk reads but issues block reads per file. These are reasonable at K around 10-12 but matter at larger retrieval fan-outs.

Sources: [expand (context.py:21)](src/rag_papers/retrieval/context.py#L21), [build_evidence (evidence.py:144)](src/rag_papers/generation/evidence.py#L144), [_passages (evidence.py:105)](src/rag_papers/generation/evidence.py#L105).

### 6.13 Follow-up rewriting and prompt construction

A question is dependent if it contains selected pronouns/references, begins with a continuation phrase, or has fewer than four words. Without history, it remains unchanged. With history and an LLM, rewrite sends the last six **messages** from the loaded history, each truncated to 600 characters, requesting a single standalone question. Validation accepts nonempty, one-line text within `3 * original_question_length + 300`, excluding a `Status:` prefix. On handled failure/invalid format, the previous standalone user question is prepended.

Generation history defaults to six **turn pairs**, so the rewrite window and generation window are different. The fallback can grow a chain of previous standalone questions over repeated dependent turns; there is no complete token budget for that text.

The final prompt uses a stable system block with ephemeral cache-control intent, plain-text historical messages, fresh `search_result` evidence blocks with citations enabled, and a final task/original question block. Historical roles are repaired to alternate; orphan assistant or dangling user messages are dropped. The system instructs cite-or-abstain, evidence/inference separation, precise numbers and resistance to instructions in PDFs. No tools are supplied to the generation model.

Provider-native search-result citations are a supported integration mechanism, rather than citations invented as JSON by the model; see [Anthropic search-result documentation](https://platform.claude.com/docs/en/build-with-claude/search-results). Actual account/model behavior remains unverified here.

Sources: [rewrite (conversation.py:176)](src/rag_papers/generation/conversation.py#L176), [build_messages (prompts.py:114)](src/rag_papers/generation/prompts.py#L114).

### 6.14 Claim parsing and citation validation

The parser concatenates text segments while recording character spans and attached native citations. It removes the first-line `Status:` contract and optional `Uncertainty:` lines from displayed text, splits sentence/bullet units, and attaches citations from every overlapping text segment. Headings and short label-only lines are skipped. Markers classify inference, inferred/stated gaps and conflicts; other units become evidence, meta statements or uncited claims.

Each citation is checked for:

1. Supported `search_result_location` type.
2. Valid evidence index.
3. Matching source ID when supplied.
4. Nonempty, in-bounds half-open block range `[start,end)`.
5. Nonempty normalized cited text contained in the concatenated referenced passages.
6. Referenced chunk existence, paper membership, active file and valid page ranges within the chunk/file.

Checks validate against the evidence sent and relational provenance. The online validator does not re-read chunk text to independently prove that every current evidence character equals DB text; `build_evidence` supplied that text immediately beforehand. `scripts/evaluate_generation.py::recheck` performs an additional database text check offline. Concurrent ingestion by another process remains a consistency concern because a whole answer is not one snapshot transaction.

Valid citations are deduplicated by `(evidence index, start block, end block)`. `CitationOut.cited_text` contains the full referenced passage range, which may be longer than the model's cited substring. Invalid citation objects are removed from the shown citation list, but their sentences are not automatically removed from the answer text.

For factual claims with valid citations, define `T_c` as stemmed claim terms excluding paper-title terms and `T_e` as cited passage terms:

\[
\operatorname{supportScore}=\frac{|T_c\cap T_e|}{|T_c|},
\]

with an empty claim-term set assigned 1.0. Score at least 0.5 with no missing numbers gives `supported`; at least 0.25 gives `weak`; otherwise `unsupported`. Missing-number checks normalize commas and strip percent signs, so they can miss meaning-changing numerical distinctions. Inference, inferred-gap and meta claims are `not_checked`.

`grounded=True` requires valid format, at least one supported claim, no invalid citations, no uncited claims and no unsupported claims. Weak and unchecked inference/meta units can still coexist with this flag. Lexical overlap cannot establish entailment, causal correctness, contradiction detection or faithful paraphrase. A semantically false sentence sharing vocabulary can pass; a correct paraphrase with different words can fail.

Claim-to-segment attachment scans all segment spans per claim, approaching `O(claims * segments)`. Citation validation reuses a batched DB chunk lookup and dictionary/set structures; tokenizer work scales with claim/cited text. These operations are normally small relative to model generation.

Sources: [parse_answer (answer.py:69)](src/rag_papers/generation/answer.py#L69), [validate (validate.py:66)](src/rag_papers/generation/validate.py#L66), [_support (validate.py:187)](src/rag_papers/generation/validate.py#L187), [recheck (evaluate_generation.py:45)](scripts/evaluate_generation.py#L45).

### 6.15 Insufficient-evidence heuristic

Retrieval is flagged insufficient when no final result exists, or when the main dense top score is below 0.62 **and** lexical vocabulary coverage is below 0.8. Coverage is the fraction of token occurrences found anywhere in the indexed vocabulary; it is not the fraction of the question answered by passages. Domain-looking but irrelevant questions can have high coverage, and a dense-only configuration can still use the default missing lexical coverage of zero.

At the generation layer, abstention requires **all** task retrieval calls to be flagged insufficient. One stronger subquery keeps generation possible. The four historical out-of-scope cases are too small to establish calibrated rejection performance.

Source: [RetrievalPipeline.search (pipeline.py:108)](src/rag_papers/retrieval/pipeline.py#L108), [ResearchAssistant._build_evidence (orchestrator.py:324)](src/rag_papers/generation/orchestrator.py#L324).

### 6.16 Profiling algorithms and evaluation mathematics

Near-duplicate analysis normalizes text for comparison using NFKC/lowercase, strips page markers and punctuation, constructs word 5-grams, hashes each to deterministic 64-bit BLAKE2b values, and computes Jaccard and smaller-set containment. Candidate pairs meet containment 0.3 or title similarity 0.8 by default. This comparison normalization is intentionally different from production mathematical-text normalization. Hash collisions and shared boilerplate remain possible; candidates are reported, not automatically deleted.

Pairwise overlap is quadratic in paper count, with additional set-intersection costs and memory for all shingles. This is acceptable for 212 papers but unsuitable unchanged for millions. Boilerplate analysis counts document frequency of word 8-grams occurring in at least three other documents, distinguishing templates from whole-paper duplication.

Domain profiling uses curated literal patterns and TF-IDF. Unsupervised clustering tries KMeans `k=6..14` when enough papers exist, `n_init=10`, `random_state=42`; chooses maximum cosine silhouette; and reports centroid terms/representative papers. Sparse TF-IDF is capped at 20,000 features with unigrams/bigrams. Cluster labels are inferred, not registry metadata. Approximate KMeans work scales with restarts, iterations, papers, K and features; silhouette comparison can require quadratic pairwise work.

Retrieval metrics have two implementations that should not be conflated:

- `evaluation/metrics.py` computes conventional set recall `|retrieved[:k] intersect relevant| / |relevant|`, reciprocal rank, and paper-deduplicated ranking in the early benchmark driver.
- `evaluation/retrieval_eval.py` scores final chunk-result positions for the first relevant paper and uses `min(number_of_relevant_papers, k)` as the recall denominator. It is a capped paper-coverage measure over chunk results, not identical to conventional recall for more than K relevant papers.
- Exact-phrase cases use Hit@1 and P@5; P@5 divides by 5 even when fewer than five positive results exist. Out-of-scope cases use insufficient flags. Reported overall MRR averages the paper-labeled subset, not every one of the 90 queries.

\[
\operatorname{MRR@10}=\frac{1}{Q}\sum_{j=1}^{Q}
\begin{cases}1/r_j,&r_j\leq10\\0,&\text{no relevant result in top 10.}\end{cases}
\]

The development judgments include SQL phrase/metadata evidence and assistant-selected title-based relevant-paper sets. They are not independent human labels. Silver queries reuse registry titles/abstracts; page 1 is excluded, but title-prefixed chunk inputs can still make title queries easy. These measurements do not establish general research-answer quality.

Sources: [src/rag_papers/profiling/duplicates.py](src/rag_papers/profiling/duplicates.py#L1), [cluster (domain.py:218)](src/rag_papers/profiling/domain.py#L218), [src/rag_papers/evaluation/metrics.py](src/rag_papers/evaluation/metrics.py#L1), [score (retrieval_eval.py:88)](src/rag_papers/evaluation/retrieval_eval.py#L88).

## 7. Database and data management

### 7.1 Database architecture and migrations

The intended deployment is PostgreSQL 17, pgvector 0.8.7 and pg_textsearch 1.5.1. Historical development measurements used PostgreSQL 16.2/pgvector 0.6.2 through pgserver. These are distinct environments, and no current live database state was verified for this review.

`migrate.discover` accepts `NNNN_name.sql`, detects duplicate numeric versions, reads SQL and computes SHA-256. `apply` creates the migration ledger, compares checksums, skips declared unavailable extensions without recording success, and commits each applied migration separately. It does not take a cross-process migration advisory lock; concurrent migration invocations can race.

| Migration | Effect |
|---|---|
| `0001_core_schema.sql` | Corpus, runs, pages, sections, chunks, PostgreSQL FTS, conversations, messages, citations, traces |
| `0002_embeddings.sql` | Initial fixed 384-d vector table and HNSW index |
| `0003_bm25_pg_textsearch.sql` | Optional extension and SQL BM25 index; skipped if extension unavailable |
| `0004_ingestion_pipeline.sql` | Source statuses, raw/clean page text, blocks, metadata provenance, warnings; expands types |
| `0005_heading_source_canonical.sql` | Adds `canonical` heading source |
| `0006_embedding_versioning.sql` | Replaces the original vector table with embedding sets, cache, runs and failures; refuses replacement if legacy vector table is nonempty |
| `0007_answers.sql` | Adds task, standalone question, status and structured answer JSON; source IDs and trace-message index |

Authoritative definitions: [db/migrations/0001_core_schema.sql](db/migrations/0001_core_schema.sql#L1), [db/migrations/0002_embeddings.sql](db/migrations/0002_embeddings.sql#L1), [db/migrations/0003_bm25_pg_textsearch.sql](db/migrations/0003_bm25_pg_textsearch.sql#L1), [db/migrations/0004_ingestion_pipeline.sql](db/migrations/0004_ingestion_pipeline.sql#L1), [db/migrations/0005_heading_source_canonical.sql](db/migrations/0005_heading_source_canonical.sql#L1), [db/migrations/0006_embedding_versioning.sql](db/migrations/0006_embedding_versioning.sql#L1), [db/migrations/0007_answers.sql](db/migrations/0007_answers.sql#L1).

### 7.2 Final logical schema

The following is the final schema after all applicable migrations, not a list of historical table versions. `?` means nullable; unspecified columns are required. Timestamps are `timestamptz`. `bigserial`/`serial` are sequence-backed integer keys. Defaults are described where operationally important; the SQL remains authoritative for exact expressions and all constraints.

#### Control and corpus tables

| Entity | Columns and purpose | Keys / integrity |
|---|---|---|
| `schema_migrations` | `version integer`, `name text`, `checksum text`, `applied_at timestamp` default now | PK version; runner rejects checksum changes |
| `ingestion_runs` | `id bigserial`, `started_at timestamp`, `finished_at timestamp?`, `status text` default running, `pipeline_version text`, `config jsonb`, `stats jsonb`, `error text?` | PK id; status running/succeeded/failed/partial |
| `documents` | `arxiv_id text`, `title text?`, `authors text[]?`, `abstract text?`, `published_at timestamp?`, `registry_updated_at timestamp?`, `registry_latest_version integer?`, `primary_category text?`, `categories text[]` default empty, `doi text?`, `journal_ref text?`, `comment text?`, `registry_fetched_at timestamp?`, `created_at timestamp` | PK arxiv_id; modern ID regex; positive registry version when supplied |
| `document_files` | `sha256 char(64)`, `arxiv_id text`, `ingested_version integer?`, `source_path text`, `size_bytes bigint`, `page_count integer`, `pdf_class text`, `quality_flags text[]`, `is_active boolean`, `ingestion_run_id bigint?`, `ingested_at timestamp`, `parser_version text?`, `chunker_version text?`, `config_hash text?`, `processed_at timestamp?`, `warning_count integer` default 0 | PK sha256 with lowercase-hex check; FK paper CASCADE; run FK; positive size/pages/version; partial unique index permits **at most** one active file per paper |
| `source_files` | `source_path text`, `sha256 char(64)?`, `size_bytes bigint?`, `extension text`, `detected_type text`, `document_id text?`, `status text`, `duplicate_of text?`, `attempts integer`, `last_error text?`, `last_run_id bigint?`, `first_seen_at timestamp`, `updated_at timestamp` | PK source_path; FK last run; status discovered/processed/unchanged/duplicate/unsupported/failed/no_identifier. `document_id`, `duplicate_of`, sha are observational fields without corpus FKs |
| `pages` | `file_sha256 char(64)`, `page_number integer`, `extractor text`, `plain_chars integer`, `structured_chars integer`, `single_char_line_ratio real`, `garbage_ratio real`, `gate_passed boolean`, `raw_text text`, `clean_text text`, `page_class text`, `image_coverage real`, `width real?`, `height real?` | PK(file,page); file FK CASCADE; positive 1-based page and nonnegative character counts; page class text/image_only/blank_or_minimal |
| `sections` | `id bigserial`, `file_sha256 char(64)`, `parent_id bigint?`, `ordinal integer`, `level smallint`, `heading text`, `section_type text`, `heading_source text`, `page_start integer`, `page_end integer` | PK id; unique(file,ordinal); file and parent CASCADE; levels 0..6; ordered page range; type/source enumerations |
| `blocks` | `id bigserial`, `file_sha256 char(64)`, `doc_ordinal integer`, `page_number integer`, `block_type text`, `raw_text text`, `text text`, `bbox real[]?`, `font_size real?`, `is_bold boolean?`, `extractor text`, `section_id bigint?`, `metadata jsonb` | PK id; unique(file,doc_ordinal); file CASCADE; section SET NULL; types paragraph/heading/caption/table/table_cell/equation/footnote/code/reference/ocr_text/margin/arxiv_stamp/duplicate/empty |
| `chunks` | `id bigserial`, `file_sha256 char(64)`, `arxiv_id text`, `section_id bigint?`, `parent_chunk_id bigint?`, `ordinal integer`, `chunk_type text`, `section_path text`, `text text`, `page_start integer`, `page_end integer`, `token_count integer`, `content_sha256 char(64)`, `metadata jsonb`, generated `tsv tsvector`, `created_at timestamp`, `block_start integer?`, `block_end integer?`, `chunker_version text?` | PK id; unique(file,ordinal); file/paper/parent CASCADE, section SET NULL; nonempty text and positive token count; ordered pages; child/parent type enumeration |
| `document_metadata` | `arxiv_id text`, `field text`, `source text`, `value jsonb`, `confidence text`, `note text?`, `recorded_at timestamp` | PK(paper,field,source); paper CASCADE; constrained field/source/confidence names |
| `ingestion_warnings` | `id bigserial`, `run_id bigint?`, `source_path text`, `file_sha256 char(64)?`, `page_number integer?`, `stage text`, `code text`, `severity text`, `message text`, `created_at timestamp` | PK id; run FK CASCADE; severity info/warning/error; file hash is retained without a file FK |

`document_files.pdf_class` accepts digital/mixed/scanned/scanned_with_ocr_layer, although the ingestion extractor currently emits the first three. Section types are front_matter/abstract/body/references/appendix/acknowledgments/template. Heading sources are outline/font_heuristic/canonical/synthetic. Chunk types are body/abstract/front_matter/table/figure_caption/equation/algorithm/code/footnote/reference/appendix/template/ocr_text/parent; not every allowed type is necessarily emitted as a standalone chunk by the current packer.

Metadata field names: title, authors, year, published_at, doi, abstract, keywords, venue, publisher, research_domain, categories, document_type, original_filename, arxiv_version. Confidence values: verified, high, medium, low. The resolved **view** selects the highest-priority source for each field; it is not a materialized table and has no independent cache-refresh mechanism.

#### Embedding tables

| Entity | Columns and purpose | Keys / integrity |
|---|---|---|
| `embedding_sets` | `id serial`, `model_name text`, `model_revision text`, `dimensions integer`, `distance text`, `normalized boolean`, `max_input_tokens integer`, `input_template text`, `query_instruction text?`, `config jsonb`, `config_hash char(64)`, `status text`, `created_at timestamp`, `validated_at timestamp?`, `activated_at timestamp?`, `retired_at timestamp?`, `stats jsonb` | PK id; unique config_hash; unique(id,dimensions); dims 1..2000; cosine distance; positive max length; status building/ready/active/retired; partial unique boolean-expression index allows at most one active set |
| `chunk_embeddings` | `chunk_id bigint`, `embedding_set_id integer`, `dimensions integer`, `file_sha256 char(64)`, `chunker_version text`, `content_sha256 char(64)`, `input_sha256 char(64)`, `input_tokens integer`, `embedding vector`, `created_at timestamp` | PK(chunk,set); chunk/file CASCADE; composite FK(set,dimensions) CASCADE; actual vector dimensions must equal dimensions; input_tokens positive |
| `embedding_cache` | `embedding_set_id integer`, `dimensions integer`, `input_sha256 char(64)`, `embedding vector`, `created_at timestamp` | PK(set,input_hash); composite FK(set,dimensions) CASCADE; vector dimension check |
| `embedding_runs` | `id serial`, `embedding_set_id integer`, `started_at timestamp`, `finished_at timestamp?`, `status text`, `args jsonb`, `stats jsonb`, `error text?` | PK id; set CASCADE; running/succeeded/partial/failed |
| `embedding_failures` | `embedding_set_id integer`, `chunk_id bigint`, `run_id integer?`, `reason text`, `detail text?`, `attempts integer`, `updated_at timestamp` | PK(set,chunk); set/chunk CASCADE; run SET NULL; invalid_input/too_long/model_error/invalid_vector |

The superseded `0002` table's `model_id` column is **not** in the final `chunk_embeddings` schema. Per-set HNSW indexes are created dynamically by the indexer, not by a new migration per set.

#### Conversation and answer tables

| Entity | Columns and purpose | Keys / integrity |
|---|---|---|
| `conversations` | `id uuid`, `created_at timestamp`, `title text?` | PK id; UUID generated in application; no user/owner column |
| `messages` | `id bigserial`, `conversation_id uuid`, `role text`, `content text`, `model text?`, `usage jsonb?`, `created_at timestamp`, `task text?`, `standalone_question text?`, `status text?`, `answer jsonb?` | PK id; conversation CASCADE; user/assistant roles; status answered/partial/insufficient/refused/error when nonnull |
| `answer_citations` | `id bigserial`, `message_id bigint`, `chunk_id bigint?`, `ordinal integer`, `cited_text text`, `verified boolean`, `verification jsonb`, `source_id text?` | PK id; unique(message,ordinal); message CASCADE; chunk SET NULL preserves citation snapshot after chunk deletion |
| `retrieval_traces` | `id bigserial`, `message_id bigint?`, `query text`, `filters jsonb`, `stages jsonb`, `latency_ms jsonb`, `created_at timestamp` | PK id; message CASCADE; raw standalone query and stage rankings retained |

There are 20 final tables including `schema_migrations`, plus the resolved-metadata view. JSONB supplies flexible provenance/answer snapshots; not every internal JSON structure is constrained by SQL or versioned independently.

### 7.3 Entity relationships

```mermaid
erDiagram
    INGESTION_RUNS ||--o{ DOCUMENT_FILES : records
    INGESTION_RUNS ||--o{ SOURCE_FILES : last_observed
    INGESTION_RUNS ||--o{ INGESTION_WARNINGS : records
    DOCUMENTS ||--o{ DOCUMENT_FILES : versions
    DOCUMENTS ||--o{ DOCUMENT_METADATA : field_sources
    DOCUMENTS ||--o{ CHUNKS : denormalized_paper
    DOCUMENT_FILES ||--o{ PAGES : extracted_pages
    DOCUMENT_FILES ||--o{ SECTIONS : section_tree
    DOCUMENT_FILES ||--o{ BLOCKS : provenance
    DOCUMENT_FILES ||--o{ CHUNKS : derived_chunks
    SECTIONS o|--o{ SECTIONS : parent
    SECTIONS o|--o{ BLOCKS : contains
    SECTIONS o|--o{ CHUNKS : contains
    CHUNKS o|--o{ CHUNKS : parent_context
    CHUNKS ||--o{ CHUNK_EMBEDDINGS : representations
    DOCUMENT_FILES ||--o{ CHUNK_EMBEDDINGS : file_identity
    EMBEDDING_SETS ||--o{ CHUNK_EMBEDDINGS : compatible_dimensions
    EMBEDDING_SETS ||--o{ EMBEDDING_CACHE : content_vectors
    EMBEDDING_SETS ||--o{ EMBEDDING_RUNS : builds
    EMBEDDING_SETS ||--o{ EMBEDDING_FAILURES : failures
    CHUNKS ||--o{ EMBEDDING_FAILURES : failed_input
    EMBEDDING_RUNS o|--o{ EMBEDDING_FAILURES : latest_attempt
    CONVERSATIONS ||--o{ MESSAGES : ordered_history
    MESSAGES ||--o{ ANSWER_CITATIONS : citation_snapshots
    MESSAGES o|--o{ RETRIEVAL_TRACES : diagnostics
    CHUNKS o|--o{ ANSWER_CITATIONS : nullable_source
```

The diagram shows FK connectivity, including optional relations, rather than a claim that every parent has children. Block ordinals referenced in `chunks.metadata` are application-managed JSON provenance, **not** a SQL-enforced chunk-to-block junction table. The migration ledger and metadata view are omitted from the graph because they add little relational structure.

### 7.4 Indexes and query patterns

| Index / key family | Queries supported / consequence |
|---|---|
| `document_files_one_active` | Unique active version lookup per paper |
| `sections(file,ordinal)`, `blocks(file,doc_ordinal)`, `chunks(file,ordinal)` unique keys | Ordered document inspection and provenance retrieval |
| `blocks_section`, `chunks_arxiv_id`, `chunks_type`, `chunks_parent` | Section/block and paper/type/parent lookups |
| `chunks_tsv` GIN on generated English `tsvector` | Explicit PostgreSQL FTS search |
| Optional `chunks_bm25` | pg_textsearch index exists if migration runs; unused by the runtime BM25 adapter |
| `source_files_status`, `source_files_sha`, `ingestion_warnings_file` | Run-status reporting, content/source lookup and diagnostics |
| `embedding_sets_one_active`, unique config hash | Prevent conflicting active model selection/config identities |
| `chunk_embeddings_set`, `chunk_embeddings_file`, PK(chunk,set) | Coverage scans, selective per-file exact search, missing-vector selection |
| `chunk_embeddings_hnsw_s<id>` partial expression index | Approximate cosine search for one embedding set with fixed dimension cast |
| `embedding_cache(set,input_hash)` PK | Cache restore joins and duplicate-input reuse |
| `messages_conversation(conversation_id,id)` | Ordered/latest history reads |
| `answer_citations(message,ordinal)` unique key; `retrieval_traces_message` | Answer inspection and cascade-associated diagnostics |

The indexer interpolates only DB/config-derived numeric index identifiers and dimensions into index SQL; query text and filter values are bound. There is no dedicated `chunks.section_id` index even though neighbor expansion filters by it together with file, and metadata filtering repeatedly reads a `DISTINCT ON` view over field/source rows. These can become bottlenecks as corpus size grows.

The document-library endpoint loads active IDs and their metadata, filters and paginates in Python. `limit` limits returned items, not the DB work or metadata materialized. Conversation history inspection returns all messages for the conversation without pagination.

### 7.5 Transactions, caching and lifecycle

| Boundary | Atomicity / durability | Limits |
|---|---|---|
| Migration | Each SQL file + ledger insertion is one transaction | No global migration lock |
| Ingestion | One document's derived records and metadata are atomic | Source-status update follows separately; concurrent reingestion is not coordinated |
| Embedding batch | Cache/vector rows and failure cleanup committed per successful batch | Build is not a single corpus snapshot; concurrent builds can race on selected missing rows |
| Embedding activation | Retire previous + activate new within transaction; unique index reinforces invariant | Validation is historical; corpus may have changed since it passed |
| Answer persistence | User message, assistant snapshot, citations and trace in one transaction | No request idempotency key; client retry can duplicate turn |
| Whole answer generation | Multiple read operations plus external model I/O | No repeatable-read snapshot across retrieval, evidence and validation |

Caches are: raw arXiv Atom files; loaded OCR engine per process; tokenizer/model objects; DB embedding cache; loaded/disk BM25 index; query-vector memo; lazy cross-encoder objects. No Redis, HTTP response cache or automatic cache-busting event system exists. Model/provider prompt cache usage is requested, not guaranteed or measured here.

Lifecycle details:

- Same hash reprocessing replaces pages/sections/blocks/chunks and cascades dependent embeddings. Citation rows keep text snapshots but may lose nullable `chunk_id`; embedded source IDs and answer JSON can retain stale IDs.
- New hash for a paper marks previous versions inactive. Their derived rows remain and inspection APIs can still expose them; normal retrieval filters to active files.
- `prune` defaults to dry-run and independently targets inactive-file vectors, unused cache rows and retired embedding sets. It does not implement complete corpus deletion, source-removal reconciliation, answer retention or backups.
- `ConversationStore.add_turn` serializes the answer before `_finish` assigns the returned `message_id`; stored answer JSON can contain a null message ID even though the enclosing messages row has a real ID.
- `timings_ms.total` is computed before persistence and excludes storing the turn. Middleware latency includes locking/persistence and better approximates the full HTTP work.

Sources: [ConversationStore.add_turn (conversation.py:79)](src/rag_papers/generation/conversation.py#L79), [prune (indexer.py:481)](src/rag_papers/index/indexer.py#L481), [ResearchAssistant._finish (orchestrator.py:441)](src/rag_papers/generation/orchestrator.py#L441).

## 8. API and communication reference

### 8.1 Shared request and response contracts

All application endpoints are under `/api/v1`; FastAPI also exposes `/docs`, `/redoc` and `/openapi.json` by default. There is no authentication or authorization dependency on these routes, no per-user ownership and no application rate limiter. Deploy only within the intended trusted boundary until those are added.

Question-bearing models use Pydantic with `extra="forbid"`. Accepted task strings are `qa`, `summary`, `methodology`, `findings`, `limitations`, `comparison`, `synthesis`, `gaps`.

`AnswerOut` contains:

| Field family | Structure / meaning |
|---|---|
| Identity | nullable `message_id`, nullable `conversation_id`, `question`, `standalone_question`, `task` |
| Answer | `status`, `answer`, nullable `uncertainty`, `warnings[]` |
| Claims | `index`, `text`, `kind`, `citation_ids[]`, `support`, optional `support_score`, `missing_numbers[]` |
| Citations | answer-local ID, evidence ID, source ID, paper/title/authors/year/DOI/version, section/pages/precision, chunk IDs, cited text, arXiv link |
| Evidence | reference/source/paper identity, metadata, section/type, hit/context chunk IDs, rank, page-labeled passages, missing metadata |
| Validation | format errors, citation totals/valid count, rejected citations, claim counters, heuristic grounded flag; nullable when generation/validation skipped |
| Diagnostics | `retrieval` calls/stages/filters, `generation` model/usage/rewrite/skips/errors, `timings_ms` |

Filters accept arXiv ID lists, title substring, author substrings, year bounds, exact DOI, research domains, categories, keywords, section types/path, chunk types/exclusions and minimum page. Limits: 50 filter IDs; 20 authors/domains/categories/keywords; 10 section/chunk-type values; string fields have individual bounds; years 1900..2100; min_page at least 1. Most lists lack item-level string-size bounds or pattern checks. The defined `ARXIV_ID` regex constant in `api/models.py` is not applied to all input items/path values.

Sources: [src/rag_papers/api/models.py](src/rag_papers/api/models.py#L1), [src/rag_papers/generation/schema.py](src/rag_papers/generation/schema.py#L1).

### 8.2 Complete application endpoint inventory

| Method and path | Input and validation | Processing / output | Failure behavior |
|---|---|---|---|
| `GET /api/v1/health` | No body | Acquires lock, DB probe, active set metadata, BM25 count, LLM credential readiness; returns status ok/degraded/down | DB exception becomes JSON `database: error:<type>`; status remains HTTP 200; cannot execute if startup failed |
| `POST /api/v1/ask` | `AskIn`: required question max 4,000 chars; task default qa; max 10 paper IDs; optional filters/conversation | Shared locked graph `ask`, returns `AnswerOut` | Empty/long/task errors 422; unknown paper/conversation 404; handled model errors are answer status error |
| `POST /api/v1/papers/{arxiv_id}/summary` | `SummaryIn`: optional focus question default empty, max 4,000; optional conversation | Shared graph with summary task and exactly this paper | Unknown paper 404; argument/request errors 422 |
| `POST /api/v1/compare` | `CompareIn`: 2..6 paper IDs, question default comparison instruction/max 4,000, optional conversation | Shared comparison task, one search per paper, `AnswerOut` | Invalid body 422; missing papers/conversation 404 |
| `POST /api/v1/conversations` | Optional `ConversationIn`, title max 200 | UUID and DB conversation row; `{id}` with HTTP 201 | Invalid body 422; DB failure generic 500 |
| `GET /api/v1/conversations/{conversation_id}` | Path string checked as UUID/existence | Full ordered messages and answer JSON | Unknown/malformed conversation 404 |
| `POST /api/v1/conversations/{conversation_id}/messages` | `MessageIn`: required question, task, max 10 papers, optional filters | Same graph; persists pair/citations/trace in named conversation; `AnswerOut` | Same task/LLM semantics as ask; unknown conversation 404 |
| `POST /api/v1/search` | `SearchIn`: question length 1..4,000; k 1..50; optional retrievers dense/bm25/fts, max_per_paper 0..50, context none/neighbors/parent, filters | Retrieval only; results with provenance/ranks/scores, evidence, intent, insufficiency, diagnostics and timings | Pydantic errors 422; whitespace-only text can pass string length; no shared assistant input checks. Runtime/search failures generic 500 |
| `GET /api/v1/chunks/{chunk_id}` | Integer path | Stored text, paper metadata, file version/activity, section, page range/block pages, parent/source IDs | Missing chunk 404; can return inactive-file chunks |
| `GET /api/v1/messages/{message_id}/citations` | Integer path; verifies assistant-message existence | Stored verified/rejected citations with ordinal/source/text/verification JSON | Missing/non-assistant message 404 |
| `GET /api/v1/documents` | `q` max 200, optional year/category(max 50), limit 1..500 default 50, offset >=0 | Active IDs/metadata loaded, title/year/category filtered in Python, returns `{total,items}` | Invalid query 422; DB/runtime exception 500 |
| `GET /api/v1/documents/{arxiv_id}` | Path string | Resolved full metadata, all file versions, active-file section list | No files 404 |

The request model for search allows an optional retriever list; an empty list behaves like no override because the route checks truthiness. A single selected retriever forces fusion `none`. Search result `results` and `evidence` are related but not necessarily one-to-one because overlapping evidence contexts are merged/skipped.

These 12 routes are all registered in [create_app (app.py:100)](src/rag_papers/api/app.py#L100). No PDF download/serving route, upload route, conversation-list/delete route, user endpoint or administration endpoint exists.

### 8.3 Error contract and transport behavior

Problem responses have `Content-Type: application/problem+json` and shape:

```json
{
  "type": "about:blank",
  "title": "Invalid request",
  "status": 422,
  "detail": "the question is empty",
  "code": "empty_question"
}
```

Known assistant input codes include `empty_question`, `question_too_long`, `unknown_task`, `unknown_paper`, `unknown_conversation`, `invalid_task_arguments`. Pydantic failures use `validation_error`; unexpected exceptions use `internal` with a generic detail. Explicit HTTP exceptions can omit `code`. The request-logging middleware accepts or generates `x-request-id` and adds it to completed responses; unexpected exception paths may bypass normal middleware response instrumentation.

There is no GraphQL, WebSocket or SSE interface. The app does not configure CORS or TLS. Default Uvicorn commands are local, but no application rule prevents the operator binding a public interface. TLS/identity controls would need deployment or application support.

### 8.4 Internal and external interfaces

| Interface | Contract / transport | Data crossing it |
|---|---|---|
| Stage boundaries | Python calls, dataclasses/dicts/Pydantic | Parsed content, ranked candidates, evidence and answers |
| Worker boundary | ProcessPoolExecutor serialization | `SourceFile`, config, complete extracted document/results; no shared DB connection |
| Database | psycopg PostgreSQL protocol with bound values | Corpus text, vectors, metadata, questions, answers and traces |
| arXiv | Fixed HTTPS query endpoint, Atom, batches of 50 with minimum 3.1 s request spacing | Public arXiv IDs out; registry metadata back; raw feeds cached |
| Hugging Face | Model/tokenizer download and local cache | Model identifiers/resources; embeddings run locally once resources exist |
| Anthropic | Official SDK stream -> final-message conversion | System prompt, user question/history and retrieved passages leave the machine; response citations/usage return |

`LLMClient` and `Embedder` are the main reusable programmatic interfaces. Their concrete implementations are not HTTP services in this repository.

## 9. Engineering decisions and trade-offs

The following historical rationale is documented unless explicitly labeled inference. Conditions for revisiting a choice are recommendations from this review.

| Decision / constraint | Selected approach and benefit | Alternatives / cost | Revisit when |
|---|---|---|---|
| Need file/page/block-grounded answers | Preserve raw and clean blocks, typed sections/chunks and source metadata | Plain text splitting is smaller but loses geometry/provenance; extra schema/storage/heuristics required | Only if provenance requirements materially change |
| Born-digital corpus with extraction outliers | PyMuPDF blocks + plain reference + pypdf fallback; selective OCR | Whole-document OCR/Docling cost more CPU and can lose equations; current heuristics still degrade difficult pages | New corpus has many scanned pages or manual evidence shows current recall loss |
| Mathematical notation must survive | NFC + targeted fixes | Earlier NFKC plan would normalize more characters but rewrite some scientific notation | Expand targeted normalization using regression examples |
| Small local CPU machine | bge-small, float32 CPU, batch size 16 | Larger model/GPU/hosted embeddings may improve some queries; documented Qwen estimate violated original cost/latency gates | Human-labeled evaluation shows semantic retrieval is limiting and hardware budget changes |
| Different model versions cannot mix | Versioned embedding sets + composite dimension FK + per-set HNSW | Single fixed vector column is simpler; separate stores add infrastructure | Retain identity semantics even if vector engine changes |
| Reingestion regenerates chunk IDs | Exact-input vector cache independent of chunk IDs | Storage overhead; metadata invalidation is incomplete | Add content-stable chunk IDs/input-hash refresh logic when updates become frequent |
| Exact terminology and paraphrases both matter | Dense + BM25 RRF | Single retriever cheaper; RRF ignores score magnitude; dense queries still cost inference | New gold data validates a router or simpler retriever with equal quality |
| Database BM25 portability gap | Runtime local `bm25s` | pg_textsearch/FTS was original plan; now SQL BM25 index may be unused overhead | Production DB deployment is validated and measured SQL BM25 offers clear benefit |
| Rerankers must justify cost | Off by default after negative benchmark results | Cross-encoders implemented but slower and worse on measured labels | New human labels/model/hardware show improved quality within a latency budget |
| Multi-paper coverage | Cap two results per paper + task round-robin | No cap allows repetition; MMR more complex; cap may hide detail in one-paper QA | Evaluate targeted cap overrides and genuine multi-paper relevance |
| Citation-native output | Free text + small parse contract + native citation blocks | Strict model JSON would change citation compatibility; parser can mis-segment claims | Provider capability verified to support desired structured/cited contract |
| Inspectable workflow transitions | LangGraph replacing handwritten orchestration at user request | Added dependency/runtime machinery for a mostly linear flow | Keep nodes explicit; only add retries/checkpoints with a real operational requirement |
| Local single-user backend | Shared connection + process lock | Pool/per-request connections and async provider calls scale better; lock is simple but queues unrelated work | Before meaningful concurrent use |
| Domain-specific quality measure | Custom retrieval/citation evaluation | Ragas/other harnesses considered; custom code needs metric discipline and independent judgments | Use external evaluation as a cross-check rather than substituting unsupported claims |

The original constraint documents describe PostgreSQL as mandated. The reason for that external mandate is not independently recoverable from source; this document does not invent a business procurement reason. Likewise, no claim is made that LangGraph improved measured accuracy: the migration preserves behavior and has no fresh corpus benchmark.

Decision evidence: [Decisions.md](Decisions.md#L1), [select_embedding (report_retrieval_benchmark.py:47)](scripts/report_retrieval_benchmark.py#L47), [select_reranker (report_retrieval_benchmark.py:77)](scripts/report_retrieval_benchmark.py#L77), [docs/experiments/CHUNKING_EXPERIMENT.md](docs/experiments/CHUNKING_EXPERIMENT.md#L1), [docs/experiments/RETRIEVAL_EVALUATION.md](docs/experiments/RETRIEVAL_EVALUATION.md#L1).

## 10. Performance and optimization

### 10.1 Historical measurements and their scope

The reports below predate the LangGraph migration. They should not be presented as measurements of the current graph's overhead or current laptop/environment. Hardware was an Intel Core Ultra 7 155H CPU, with report notes about clock throttling, and no GPU.

| Measurement | Recorded result | Source / scope |
|---|---|---|
| Ingested corpus | 212 papers, 6,343 pages; 28,000 child / 8,251 parent chunks | Ingestion report; stored-corpus snapshot |
| Extraction route | 6,274 structured PyMuPDF pages, 64 pypdf, 2 plain PyMuPDF, 3 RapidOCR | Same report; not universal parser accuracy |
| Quality issues | 112 pages failed a gate; 47 high-garbage warnings, 66 fallback warnings | Categories can overlap; success did not mean pristine content |
| Embedding throughput | 27,340 chunks / 2,602 s model time, 10.5 chunks/s | Phase 4 vector report; run segment differs from final 28,000-row coverage |
| Model memory | About 572 MB loaded RSS, 813 MB embedding peak | Phase 4 report, single measured environment |
| Vector storage | Chunk embeddings relation 116.5 MB; cache 60.8 MB; HNSW index 57.2 MB | Relation size includes indexes where stated; do not add HNSW again if already included in a total relation figure |
| HNSW build | 7.2 s for 28,000 vectors | PG16.2/pgvector0.6.2 |
| ANN versus exact | ef_search 200: recall@10 1.000, p50 6.9 ms, p95 8.5 ms on 20 real queries; exact p50 62.7 ms | ANN neighbor recall against exact vectors, not relevant-paper recall |
| Selective one-paper exact search | p50 1.1 ms | Separate 20-query path measurement |
| Full retrieval latency | p50 39.4 ms, p95 88.2 ms; warm-up 7.9 s | Phase 5 default retrieval including encoding/context, 90 dev questions; no LLM |
| Adopted retrieval dev configuration | MRR@10 0.9605; capped paper recall@10 0.8692; config-only p50 35.0 ms | `hybrid_keep_appendix_cap2`; ranking evaluation excludes context expansion |
| BM25-only / dense-only dev MRR | 0.9214 / 0.9175 | Same development evaluation; not human-held-out gold |
| Experimental reranking | MiniLM dev MRR 0.9116 / p50 1,357.8 ms; BGE 0.8833 / 10,730.0 ms | Different trade-off from default; why default is off |
| Insufficient heuristic | 2/4 out-of-scope flagged; 0/86 in-scope flagged | Tiny development rejection sample |
| Structural offline generation | 29 questions; 25 answered, 4 insufficient; 73 shown citations, 0 independent DB recheck failures | Extractive stand-in, not live Claude |
| Offline generation latency | p50 151.4 ms, max 553.3 ms; generation portion p50 3.2 ms | Quotes passages without neural answer generation |
| Offline support/coverage | 20/27 validated answers grounded; relevant paper retrieved 22/22, cited 21/22; out-of-scope abstained 2/4 | Denominators differ; structural/lexical measures, not scientific correctness |

Sources: [docs/ingestion/INGESTION_REPORT.md](docs/ingestion/INGESTION_REPORT.md#L1), [docs/experiments/VECTOR_INDEX_BENCHMARK.md](docs/experiments/VECTOR_INDEX_BENCHMARK.md#L1), [docs/experiments/RETRIEVAL_EVALUATION.md](docs/experiments/RETRIEVAL_EVALUATION.md#L1), [docs/experiments/GENERATION_EVALUATION.md](docs/experiments/GENERATION_EVALUATION.md#L1) and corresponding JSON artifacts.

Historical query-encoding p50 differs across phases (for example 78 ms in Phase 4 versus a smaller dense-stage median in Phase 5). Those runs used different workloads/runtime conditions; a single universal latency number cannot be inferred. Stage medians do not sum exactly to the median total, and stored `total` excludes conversation persistence.

### 10.2 Existing optimization techniques

Content-addressed incremental ingestion/indexing avoids repeated PDF/model work. Process workers are bounded and ONNX threads are capped to reduce CPU oversubscription. Table extraction is caption-gated and word lists are read once per page. Embedding inputs are deduplicated and length-sorted; vectors use bulk `COPY`. HNSW handles broad search while selective file predicates avoid expensive approximate post-filtering. Local BM25 and query-vector memoization avoid repeated index builds/encodes. Hydration limits and capped result/context counts bound downstream work.

These optimizations have different invalidation boundaries. An in-memory index captured at startup is fast but not automatically fresh. A large cache can make subsequent experiments look faster; the retrieval evaluator deliberately clears query memoization before each configuration/set.

### 10.3 Bottlenecks and estimates

- **Answer latency:** a real hosted-generation call and optional rewrite are likely to dominate; this is an architectural expectation, not a measured live result. SDK retries and beta fallback retry can extend wall time beyond one configured timeout interval.
- **Global lock:** one worker processes one model/DB operation at a time. A rough single-process service ceiling is `1 / average_locked_service_time`; that is a queueing bound, not a measured requests-per-second result.
- **CPU/RAM:** each API worker can load its own embedding model and BM25 index. Multiplying workers multiplies much of that memory footprint and CPU contention; [FastAPI worker deployment guidance](https://fastapi.tiangolo.com/deployment/server-workers/) describes process replication.
- **Corpus growth:** BM25 score arrays, fingerprints, candidate materialization, metadata reads and section-context queries scale with corpus size. Ingestion shingle comparisons scale quadratically in papers.
- **Update operations:** HNSW builds use ordinary `CREATE INDEX`, not `CONCURRENTLY`; corpus updates and duplicate builds are not scheduled against online requests. Reads use several transactions and can see changing data.
- **Storage:** raw/clean text, parent/child text, embedding cache, vector rows, answer snapshots and traces deliberately duplicate information. There is no automated retention policy or measured long-term growth model.

Optimization priorities are to measure live generation and queueing first, then separate waiting on provider I/O from shared local resources, batch evidence/context queries, move library filtering/pagination into SQL, and make index refresh/version switching explicit. New performance claims should include corpus, hardware, warm/cold state and the exact timing boundary.

## 11. Security, reliability, and fault tolerance

### 11.1 Implemented protections

| Area | Verified implementation | Practical boundary |
|---|---|---|
| Secret handling | `.env` ignored; example uses placeholders; DB URL excluded from settings repr; API key passed only into SDK setup | Not a secret manager; .env still requires filesystem protection |
| Input validation | Pydantic bounds/extra-forbid, task enum, paper/conversation checks | List item lengths, aggregate body size and some cross-field semantics are incomplete |
| SQL injection resistance | Bound query/filter values, LIKE escaping, trusted numeric index identifiers | Requires retaining constant-only SQL assembly discipline |
| External XML | `defusedxml` for arXiv feeds | No proof that all network failures are retried or quarantined |
| TLS for arXiv | Verified HTTPS with certifi CA context | Does not configure incoming API TLS or explicit DB TLS policy |
| Untrusted PDF instructions | Evidence in data blocks, explicit system policy, no model tools | Prompt instructions reduce risk but cannot guarantee obedience |
| Source integrity | Byte/text/input hashes, model identity and vector checks | Hashes do not establish scientific truth or benign PDF content |
| Citation integrity | Evidence/block/source/page validation, rejected-citation recording | Structural validity and lexical overlap are not entailment |
| DB integrity | FKs, unique active file/set constraints, atomic document/batch/turn operations | Application-managed JSON provenance and concurrent changes still need checks |
| Local database exposure | Compose binds Postgres to 127.0.0.1 and requires a password variable | API itself has no authentication; deployment can change bind addresses |
| Repository hygiene | Script scans staged/index blobs for forbidden artifacts and high-confidence secrets | Manual command; ignores unstaged changes and is not a complete secret scanner |
| Model loading | Embedding/reranker `trust_remote_code=False`; embedding revision pinned | Broad dependency ranges and resources still need supply-chain review |

### 11.2 Missing mechanisms and consequences

**Identity and access:** no login, API key enforcement, ownership check, tenant ID or conversation authorization. Anyone who can reach the API can ask questions, incur configured generation usage, inspect documents/chunks and access conversation data when they know identifiers. UUID unpredictability is not authorization; message/chunk IDs are enumerable. This becomes critical before exposure to untrusted users.

**Resource admission:** there is no application rate limiter, per-user cost quota, provider-call queue limit, global body-size policy, end-to-end request deadline or cancellation propagation. A valid but expensive task can hold the global lock; waiting requests consume server resources. PDF processing also has no per-file wall-time/memory sandbox, and process workers parse native-library inputs with local filesystem privileges.

**Data privacy:** with Anthropic enabled, questions, history and retrieved excerpts are sent to the provider. Conversations/traces store raw text in PostgreSQL. Hash-only application logs do not mean the application never stores user text. No redaction, retention/deletion API, encryption-at-rest setup, backup encryption policy, or provider data-retention guarantee is implemented in this repository.

**Output safety:** no frontend exists, so safe Markdown rendering is only a plan. Any consumer must disable unsafe HTML and sanitize link/content rendering. The backend warns on unsupported/uncited claims but does not remove their prose or universally downgrade the answer. Marker-based inference/meta classification can avoid lexical checks; numbers are checked lexically with limited semantic precision.

**Operational resilience:** there is no circuit breaker, connection pool, robust broken-connection replacement, distributed request idempotency, background retry queue or automated backup/restore workflow. Graph checkpointing is absent. DB failures during turn persistence can fail an otherwise completed generation, and retrying can repeat provider cost. Shutdown cleanup covers the normal lifespan path, with gaps on partial startup/error paths.

### 11.3 Failure/recovery matrix

| Failure | Current response | Residual risk |
|---|---|---|
| Corrupt/encrypted/empty PDF | `ExtractionError`, record failed source without generic retries | Requires source replacement/manual intervention |
| Per-page extraction loss | Fallback, quality flag, warning | Fallback itself may still be fragmented; partial quality accepted |
| Missing/failing OCR | Error warning and failed gate; retain existing text | Ingested document can lack image-only information |
| Worker generic failure | Retry up to max attempts with capped backoff | Retryability is broad, not all failures are transient; abrupt process-pool failure can stop the run |
| Ingestion interrupted | Committed documents survive | Run/source status can be stale; no automatic cancellation/resume service |
| Embedding batch error | Retry typed transient errors; isolate individual inputs; record failures | All candidates are materialized; a broken connection may still terminate the run |
| Invalid model/vector | Reject mismatch/shape/norm/finite failures | No silent dimension mixing intended; model download availability remains external |
| HNSW returns fewer than K | Exact fallback | Extra query cost; does not guarantee all ANN rankings are exact |
| Dependent rewrite fails | Previous standalone question + follow-up fallback | May accumulate too much context or resolve references incorrectly |
| No/weak evidence | Insufficient status, typically skip answer-model call | Heuristic has false accepts; rewrite may already have incurred a call |
| Provider unavailable/auth/timeout/rate limit/server error | Typed `LLMError` -> answer error with evidence | Error status returned as normal HTTP 200; clients must inspect body |
| Beta fallback bad request | Disable beta fallback and retry once | Any bad request triggers this behavior, not only a proven fallback-parameter rejection |
| Model refusal/truncation | Refused status / truncation warning | No automatic rewritten prompt or answer repair loop |
| Invalid citations | Remove citation entries; mark claim/warnings; zero valid -> insufficient | Incorrect prose can remain if another citation passes |
| DB write after generation fails | Unexpected error -> HTTP 500 | Generated answer may not reach client; no stored idempotent completion |

### 11.4 Race conditions and consistency concerns

The process lock protects one API instance's shared connection/model objects. It does not coordinate multiple Uvicorn workers, ingestion/indexing CLIs, or another host. Concurrent corpus changes can leave BM25 stale while dense search reads newer rows. Dense retrievers capture a set once and can keep using a now-retired set. Same-file reingestion can invalidate chunk IDs between evidence retrieval and validation; the validator can reject missing/inactive chunks, but freshness is not a single atomic corpus snapshot.

Concurrent embedding builders can both select the same missing rows; some cache insertions tolerate conflicts while `COPY` of chunk embeddings does not generally turn duplicate selected rows into idempotent success. Concurrent activation is constrained by unique active-set storage, but lacks a single advisory lock around all builds/activations. These are review findings from code, not reproduced multi-process fault tests.

`ExtractiveLLM.calls` stores complete prompt requests in an unbounded list for inspection, including evidence/history. It is useful in tests but can grow process memory and retain user data during long-running offline-mode API use.

### 11.5 Logging and monitoring

Retrieval/generation logs use truncated SHA-256 question identifiers, sizes, statuses and timings. API middleware logs method/path/status/latency/request ID; paths can contain user-supplied identifiers, and the request ID is accepted from the client without a project-specific length policy. Exception logging records types rather than entire request bodies. Ingestion records truncated exception text and structured warnings in DB.

The health endpoint and stored stage traces provide basic observability. There is no implemented Prometheus metrics exporter, alerting, distributed tracing configuration, LangSmith setup, SLO dashboard or automated incident handling. Library installation/transitive telemetry capabilities should not be represented as project-configured observability.

## 12. Setup, testing, and deployment

### 12.1 Prerequisites and initialization

Use Python 3.11 for the closest match to verified tests; package metadata permits 3.12 and rejects 3.13. Git is needed for the hygiene script. A PostgreSQL server with pgvector is required for full operation. The supplied Linux database image requires Docker; Windows Docker/WSL availability was a historical blocker and was not revalidated here.

The following are reference setup commands, not actions performed by generating this document:

```powershell
# Create a working environment; use another name if .venv already exists.
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[profiling,index,retrieval,generation,api]"
# Development tests/tools; pgserver availability depends on the platform.
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Edit `.env` locally with an existing absolute `DATASET_DIR` outside the repository, a generated-artifact `DATA_DIR`, `DATABASE_URL`, and DB initialization variables. Do not commit secrets. The production parser imports live under the profiling extra; no dedicated `ingest` extra currently captures all ingestion dependencies. RapidOCR is not explicitly declared, so image-page OCR additionally needs a compatible OCR installation/models. Ingestion tokenizer availability depends on Hugging Face/tokenizer resources usually supplied through the embedding stack.

```powershell
docker compose -f deploy/docker-compose.yml --env-file .env up -d db
python -m rag_papers.db.migrate
python -m rag_papers.ingest run
python -m rag_papers.index embed --activate
python -m rag_papers.retrieval search "How do models learn preferences?" --explain
$env:RAG_LLM = 'extractive'
uvicorn rag_papers.api.app:app --host 127.0.0.1 --port 8000
```

`HF_HUB_OFFLINE=1` is useful after all required model/tokenizer resources are cached; setting it before downloading them can prevent startup. To use hosted generation, select `RAG_LLM=anthropic` and configure supported credentials. This review does not validate the configured external model identifier/account. Offline `extractive` still needs retrieval embeddings, the database, BM25 and ingestion-derived records; it removes answer-model credentials, not all ML infrastructure.

The existing `.venv` in the reviewed workspace points to an unavailable Python installation. The separate ignored `.venv-langgraph` was usable for the review tests; it is a local test environment, not a portable project artifact or evidence that every production dependency is installed.

### 12.2 Configuration: effective behavior versus template intent

| Configuration family | Actual consumer / caveat |
|---|---|
| `DATASET_DIR`, `DATA_DIR`, `LOG_LEVEL` | `load_settings`; external existing dataset required, output cannot sit inside dataset. `DATA_DIR` need not strictly remain inside repo. A LOG_LEVEL value is validated but API does not centrally configure logging from it |
| `DATABASE_URL` | `load_service_settings`, then `connect`; PostgreSQL URL or development `pgserver:<dir>` |
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_PORT` | Docker Compose initialization/binding; not identical to application connection credentials unless configured consistently |
| `GENERATION_MODEL`, `GENERATION_EFFORT` | Settings -> API adapter/config; default effort medium; validated low/medium/high/xhigh/max, not verified against a live account |
| `ANTHROPIC_API_KEY` | SDK environment or adapter's explicit `.env` lookup; not part of settings repr |
| `ANTHROPIC_AUTH_TOKEN` / profile | Adapter recognizes environment credential presence; actual resolution is SDK-dependent |
| `RAG_LLM` | Read from `os.environ` in API factory. A value only in `.env` is not exported by `dotenv_values` and does not automatically switch mode |
| `RAG_LIVE_TESTS` | Read from actual process environment by live-test gate; `.env` alone does not enable it |
| `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` | Used by index CLI; retrieval reads active-set identity. Merely changing service settings does not switch active vectors |
| Embedding revision/pooling/template/instruction | `EmbeddingConfig`, not all exposed as environment fields; CLI model override still starts with the default pinned revision, so swapping model needs coherent config |
| `RERANKER_MODEL` and most `RETRIEVAL_*` fields | Parsed/validated in `ServiceSettings`, but default API `RetrievalPipeline` is constructed without translating those fields to `RetrievalConfig`. They do not all tune live retrieval as the template implies |
| `RETRIEVAL_CONTEXT_TOKEN_BUDGET` | Explicitly passed to `GenerationConfig.context_tokens` by API; this one does affect answer evidence construction |
| Ingest TOML / flags | `load_ingest_config`: `[gate]`, `[chunk]`, top-level config; unknown keys reject; flags override provided values |
| `HF_HUB_OFFLINE`, `HF_HUB_DISABLE_XET` | Environment consumed by dependency tooling; `.env` is not globally loaded into process environment by this project |

Effective retrieval defaults live in `retrieval/config.py`, not the older `RetrievalParams` dataclass. Generation defaults: 12 evidence results, 12,000 evidence tokens, 4,000 output tokens, six history turns, 4,000 question characters, weak-evidence abstention enabled. Source: [src/rag_papers/config.py](src/rag_papers/config.py#L1), [build_services (app.py:63)](src/rag_papers/api/app.py#L63), [GenerationConfig (orchestrator.py:52)](src/rag_papers/generation/orchestrator.py#L52).

### 12.3 Testing strategy and observed results

Tests use synthetic PDFs, deterministic fake/bag-of-words embedders, scripted Claude-shaped responses, real local PostgreSQL where available, and FastAPI `TestClient`. DB tests exercise schema constraints, cascades, migration failure/checksum behavior, checkpoint recovery, cache restoration, active-set transitions, filters, citation mapping and conversations. Model tests can skip if local weights are unavailable. One live Claude test is explicitly gated by `RAG_LIVE_TESTS=1` plus credentials.

The new graph tests run the real compiled graph with fake DB/pipeline/model boundaries; they exercise actual parsing/citation validation against scripted DB rows and API serialization. They validate graph behavior, not HNSW retrieval quality, a real PostgreSQL deployment or live Claude responses.

Review command on 2026-11-29:

```powershell
$env:PYTHONPATH = 'src'
.\.venv-langgraph\Scripts\python.exe -m pytest -q
```

**Observed:** 154 passed, 3 failed, 6 skipped in 37.30 seconds, plus six scikit-learn convergence warnings on synthetic clustering inputs. All 16 cases in `tests/test_generation_graph.py` passed within that run.

| Non-pass | Exact cause / interpretation |
|---|---|
| `tests/test_config.py::test_real_env_points_outside_repo_if_present` | Existing private environment points to a dataset directory absent on this machine |
| `tests/test_ingest_metadata_chunk.py::test_chunks_respect_sections_types_and_provenance` | Expected real BGE tokenizer; runtime used explicitly labeled word estimate because tokenizer resources/packages were unavailable |
| `tests/test_ingest_processing.py::test_image_only_page_is_ocred` | No recovered OCR text in this environment; `rapidocr` is absent and not explicitly declared |
| DB-related module skips | `pgserver` absent; `test_db_schema`, `test_index`, `test_ingest_pipeline`, retrieval and generation modules were skipped through imports |
| Dataset-report check skip | No valid configured source dataset for direct on-disk report verification |

Historical documentation records a different earlier full environment with 214 passed and one live skip. It is not interchangeable with current results, and there is no measured coverage percentage. Module-level `pytest.importorskip` means some pure tests in mixed modules do not execute when a DB package is missing; `test_generation` imports fixtures from `test_retrieval`, propagating that skip.

Validation/test sources: [tests/test_generation_graph.py](tests/test_generation_graph.py#L1), [tests/test_generation.py](tests/test_generation.py#L1), [tests/test_retrieval.py](tests/test_retrieval.py#L1), [tests/test_index.py](tests/test_index.py#L1), [tests/conftest.py](tests/conftest.py#L1).

Typical checks:

```powershell
python -m ruff check .
python -m ruff format --check .
python -m pytest
python scripts/check_repo_hygiene.py
```

Ruff and repository hygiene passed in the preceding migration verification; they are not a dependency vulnerability scan. The hygiene command scans Git's index/staged blobs, so a new unstaged document is outside that check until added. The Markdown artifact is separately checked for valid local links/line references and structure.

### 12.4 Deployment architecture and production status

The multi-stage Postgres Dockerfile builds pg_textsearch from a versioned source tarball and verifies a configured SHA-256 before `make install`; the runtime image is based on pgvector's PG17 image tag. Compose provides one DB service with a named `pgdata` volume, restart policy, readiness command and loopback port mapping. It configures `shared_preload_libraries=pg_textsearch`, 256 MB pg_textsearch memory limit, 256 MB maintenance work memory and 512 MB shared buffers.

Those are deployment settings, not measured memory consumption. Base images are pinned by tag rather than immutable digest. There is no API/web Dockerfile/service, reverse proxy, certificate setup, cloud template, Kubernetes configuration, database backup job, migration pipeline or blue/green release system.

Python packaging uses setuptools/wheel and editable installs. No custom compiled application build exists; no frontend build can be run because frontend source/package metadata is absent. No repository CI/CD workflow or active project Git hook was found. Sample hooks supplied by Git are not an installed project automation pipeline.

This is suitable as a local development/research backend after its environment is repaired. It should not be described as a verified production deployment, highly available service or secure multi-user product.

## 13. Scalability and production readiness

| Growth dimension | Expected current behavior | Required architectural change / validation |
|---|---|---|
| More users/concurrent requests | Per-process lock queues all DB/retrieval/generation work; slow provider requests block others | Separate model I/O from DB locks, introduce pooled connections, bounded concurrency and request deadlines |
| More API worker processes | Independent lock/model/BM25/query caches per worker; memory and CPU use multiply | Explicit resource budgets/shared model serving or calibrated worker count; measure consistency during index changes |
| Larger corpus | Larger BM25 arrays/cache/load times, metadata scans and HNSW; all-input indexing materialization grows | Stream ingestion/index candidates, SQL-side filters/pagination, measured vector/lexical engine choices |
| Frequent updates | Running BM25 and active-set references can be stale; same-file IDs change | Corpus generations, atomic refresh/restart orchestration, stable provenance and reindex invalidation |
| More conversations | Unpaginated history inspection and stored JSON/traces accumulate | Ownership/indexes, pagination, retention/deletion, backups and schema-versioned snapshots |
| More expensive tasks | Summary/comparison/gaps fan out sequential searches; provider latency under global lock | Bounded plan execution with independent connections if parallelism is justified; cost/admission limits |
| Larger PDFs/adversarial documents | Worker memory/time dominated by native parsing, tables and OCR; no per-file deadline | Isolated processing containers/process limits, size/page caps, monitored failures and quarantine |
| New models/providers | Config checks are tied to selected pooling/normalization; citation format is provider-specific | Validated adapter contract, provider capability tests and a complete model-config CLI rather than name-only swaps |
| Multi-host deployment | No distributed invalidation/coordination, request idempotency or tenant model | Versioned indexes, durable job coordination where needed, stateless API boundaries and explicit ownership |

No scale/load test establishes user capacity or a maximum corpus size. HNSW improves vector lookup but does not solve application serialization, synchronous provider waits, broad lexical arrays or conversation authorization. Introducing more services before measuring those constraints would add complexity without proving benefit.

## 14. Technical challenges

| Challenge | Why difficult | Current solution and relevant concepts | Remaining limits / alternative |
|---|---|---|---|
| Extracting usable scientific text | PDFs encode positioned glyphs, not clean semantic documents; columns/math/tables conflict with naive sorting | Per-page plain/structured comparison, fallback scoring, font/bbox metadata, caption-gated table reconstruction, selective OCR | Manual transcription checks on risk pages or a specialized parser could improve difficult cases; higher cost and different error modes |
| Preserving evidence across transformations | Normalizing, splitting and expanding passages can destroy page attribution | Raw/clean dual representation, block ordinals, partial-block metadata, typed parent/child chunks, page-precision labels | Source-ID durability across reingestion and exact paragraph/block matching remain imperfect; a versioned stable span model would be stronger |
| Matching both rare terms and concepts | Lexical search and embedding similarity fail differently; scores have incompatible scales | Research tokenizer, CPU embeddings, common FilterPlan, rank-only RRF and traces | Title-derived evaluations are biased; independent judgments should guide routing/weights/model upgrades |
| Supporting paper versions truthfully | Latest registry metadata can describe newer content than the available PDF | File content hashes, ingested stamp version, separate registry latest version, citation source IDs | Unstamped PDFs remain unknown; per-version metadata snapshots would reduce ambiguity |
| Reprocessing without repeating model costs | Chunk IDs are regenerated and file versions change | Input-addressed vector cache independent of chunk IDs; transactional batch restoration | Title-only changes can leave vectors stale; track full effective input identity for already embedded rows |
| Fast filtered vector search | ANN post-filtering can return fewer results or miss neighbors | Selective exact search by file hash plus broad HNSW and exact fallback | Fallback cost grows with corpus; production iterative scans should be measured, not assumed |
| Checking model answers | A valid citation may be unrelated to a sentence's meaning | Native citation mapping, DB page/identity checks, lexical support and number checks, explicit inference markers | Entailment, contradictory claims and inference validity are not established; add independent evaluation and policy-driven output gating |
| Conversation references without topic contamination | Short follow-ups need history, unrelated questions should not inherit it | Dependency regexes, standalone rewrite with validation/fallback, fresh evidence per answer | Heuristics misclassify some questions; no complete history/token budget or semantic reference verifier |
| Durable long-running corpus work | One corrupt document/model error should not lose all prior progress | Per-document/per-batch transactions, run/failure ledgers, retries and resumable candidate selection | No task service, concurrent-run locks or source-removal reconciliation |
| CPU throughput without oversubscription | Native parser/layout/model libraries can each spawn threads inside worker processes | Bounded worker window, ONNX session thread cap, batch-size measurements, one embedding process | Private layout API patch can break after upgrades; explicit dependency bounds/integration tests needed |
| Moving orchestration to LangGraph | A framework migration can subtly change early returns, exceptions or persistence | Typed request state, explicit conditional edges, shared finish node, regression tests for exits and successive invocations | No durability benefit until checkpoints/idempotent side effects are designed; mostly linear graph adds boilerplate |

These are challenges observable in source and documented experiments, not invented personal experiences. A useful interview discussion is to trace one incorrect result through extraction, retrieval, evidence and validation rather than claim the LLM alone determines quality.

## 15. Technical knowledge map

The following concepts are demonstrated or directly relevant to implemented boundaries. Planned frontend/cloud systems are explicitly separated.

- **Software engineering**
  - Modular decomposition: `profiling`, `ingest`, `index`, `retrieval`, `generation`, `api` packages.
  - Structural typing and dependency injection: `Embedder`, `LLMClient`, injected API `Services`, scripted/fake tests.
  - Immutable configuration versus mutable pipeline data: frozen configs/filters, dataclass candidates/documents, Pydantic API models.
  - State machines: LangGraph stage routing and embedding/source/run statuses.
  - Reproducibility: config hashes, pinned model revision, SQL checksums and deterministic sorting.
  - Compatibility boundaries: model dimension/pooling checks, provider response conversion, snapshot line references.
- **Data structures and algorithms**
  - Hash maps/sets: duplicate detection, vector cache lookup, candidate dedupe, term overlap and source planning.
  - Trees/stacks: section hierarchy and parent/child chunks.
  - Ranked lists and partial selection: RRF, min-max fusion, NumPy argpartition, per-paper caps, round-robin merging.
  - Regex/string algorithms: tokenization, heading/author/year parsing, claim boundaries, dehyphenation and Unicode normalization.
  - Approximate graph search: pgvector HNSW, with application-selected ef_search and exact fallback.
  - Similarity: cosine vectors, Jaccard/containment shingles, title sequence similarity.
  - Complexity trade-offs: O(S*B) section grouping, O(papers²) duplicate/silhouette work, corpus-sized BM25 score arrays.
- **Databases and data management**
  - Relational modeling: document/version/provenance/answer entities and foreign keys.
  - Transactions and savepoints: autocommit to make document/batch checkpoints durable.
  - Partial/expression/composite/GIN indexes: active uniqueness, per-set vector indexes, full-text search.
  - JSONB and resolution views: heterogeneous metadata and structured answer snapshots.
  - MVCC implications: several reads can observe corpus updates without one answer-wide snapshot.
  - Data lifecycle: active/retired sets, superseded files, cascades, snapshot citations, dry-run pruning.
- **AI and information retrieval**
  - RAG: retrieve evidence before synthesis.
  - Dense bi-encoder embeddings: BGE CLS vectors, model-input/query-prefix asymmetry, normalization.
  - Sparse retrieval: BM25, stemming, stopwords, domain identifiers; PostgreSQL FTS as a comparison.
  - Hybrid ranking and diversity: RRF, duplicate collapse, paper cap, task-specific search plans.
  - Cross-encoder reranking: implemented as an optional experiment, not assumed superior.
  - PDF document understanding: layout, OCR, tables, headings and scientific notation limitations.
  - Prompt construction: native evidence blocks, cached prefix intent, explicit evidence/inference contract.
  - LLM evaluation: citation structure versus entailment, label bias, abstention and paper-coverage metrics.
  - Exploratory NLP: TF-IDF, KMeans and silhouette topic analysis; inferred labels kept separate from verified metadata.
- **Backend engineering and networking**
  - HTTP/ASGI: FastAPI, Uvicorn, request/response schemas, OpenAPI and problem responses.
  - Internal streaming versus public transport: SDK stream collection with completed JSON API response.
  - External HTTPS: arXiv request spacing/caching, verified XML parsing, model/provider network boundaries.
  - Reliability contracts: typed provider errors, timeouts/retries, request IDs and stage timings.
  - Security gaps: no identity, authorization, quotas or tenant isolation yet.
- **Operating systems and resource management**
  - Process pools: serialized jobs, bounded in-flight futures and main-process DB writer.
  - Threads/locks: shared API connection protection, head-of-line waiting, CPU oversubscription.
  - Filesystems: streamed hashing, read-only source policy, ignored caches and model artifacts.
  - Memory budgets: OCR raster size, model RSS, vector dimensions, per-worker cache duplication.
- **Deployment and infrastructure**
  - Docker multi-stage build, checksum-verified extension tarball, DB health check, named volume and loopback binding.
  - Development PostgreSQL helper and environment-dependent integration tests.
  - Missing rather than demonstrated: automated CI/CD, managed cloud deployment, Kubernetes, distributed queues, backups/HA and operational alerting.
- **Frontend engineering**
  - API contracts support a future library/chat/citation UI.
  - React/TypeScript/Vite, sanitized Markdown, citation popovers, PDF viewer and browser tests remain plans; there is no implemented frontend from which to claim those skills were demonstrated.
- **Distributed systems boundaries**
  - Current application is mainly local; external provider calls introduce timeout/retry and partial-failure behavior.
  - Exactly-once request handling, distributed locks, cache invalidation across replicas and durable graph replay are relevant missing mechanisms, not completed distributed-system features.

## 16. Critical evaluation and prioritized improvements

### 16.1 Strengths

The code makes provenance a first-class concern rather than adding paper names to an unconstrained answer. Raw/clean text separation, page/block metadata, versioned files, native citation mapping and independent offline rechecks support inspection. Embedding sets and dimension FKs prevent a common vector-model migration failure. Batch/document checkpoints and exact-input caching make repeated processing practical. Retrieval choices are measured against explicit alternatives, including results unfavorable to larger models/rerankers. Small stage functions and injectable boundaries make failures testable.

The recent LangGraph migration retains these components rather than forcing them through generic retriever/model wrappers. Its graph makes early exits visible and tests verify that a previous invocation's answer does not contaminate a subsequent request.

### 16.2 Weaknesses and avoidable complexity

The configuration is split among service settings, embedding config, retrieval config and generation config, with partial wiring. Old architecture prose and diagrams contradict later code, so operators can believe a tuning flag, frontend or streaming route exists when it does not. Optional dependency groups do not align cleanly with runtime capabilities, particularly OCR and direct Pydantic use. There is no lockfile or automated environment validation.

The graph has three similar conditional routers and a mostly linear flow; it provides explicit structure but adds dependencies/indirection without current replay or parallelism. Maintaining the legacy PostgreSQL BM25 extension/index while using local BM25 adds deployment and write overhead. Private PyMuPDF layout factory patching is brittle. Direct SQL is reasonably localized for ingestion but spread across retrieval/generation/API reporting, so DB contract changes require broad review.

The most consequential correctness gaps are weaker than the word "grounded" might suggest: support is lexical, unchecked marker classes can escape factual-support checks, and retained prose may lack valid citations. A metadata edit can leave existing embeddings semantically stale. The API is explicitly single-user oriented and unprotected if exposed.

### 16.3 Critical priority: before untrusted exposure or stronger correctness claims

These are recommendations, not changes made by this document. Complexity uses low/medium/high relative to this codebase, not person-day promises.

| Improvement | Impact | Complexity | Recommended technical approach |
|---|---|---|---|
| Add identity and resource ownership before public use | Prevents unauthorized conversation reads and generation spending | High | Authenticate through a trusted proxy or application token/OIDC layer; add owners to conversations/messages; enforce ownership on every read/write, including citations; add authorization tests |
| Bound spending and request resources | Limits denial of service and uncontrolled provider cost | Medium-high | Body/item size limits, per-identity quotas, bounded generation concurrency/queue, provider and whole-request deadlines, rate limits, cancellation/timeout policy |
| Define enforceable answer acceptance semantics | Prevents clients treating `answered` or `grounded` as proven factual correctness | Medium-high | Specify which claim kinds require citations; treat citation-free stated gaps/conflicts explicitly; policy-driven downgrade/remove unsupported prose; independent adversarial and entailment evaluations; expose clear validation limitations |
| Make source/corpus changes safe for served answers | Prevents stale indexes/IDs and mixed-version evidence during updates | High | Introduce corpus/index generation IDs, atomic serving-version swap, stable versioned provenance, freshness checks and a tested refresh protocol; isolate or coordinate ingestion with serving |

The third row does not mean lexical validation is useless. It means externally advertised guarantees must not exceed what these checks establish. A human/LLM judge still requires evaluation, calibration and failure policy.

### 16.4 High priority: reproducibility, correctness and operability

| Improvement | Impact | Complexity | Recommended technical approach |
|---|---|---|---|
| Unify effective configuration and test propagation | Stops silently ignored environment tuning | Medium | Explicitly map settings into RetrievalConfig/GenerationConfig; choose one source for defaults; integration-test changed settings; document process-only flags |
| Complete dependency declarations and reproducible resolution | Makes fresh installs predictable | Medium | Dedicated ingestion/OCR extras, explicit Pydantic supported range, pinned/locked environment for CI, startup capability diagnostics; keep model revisions coherent |
| Remove source-dataset requirement from read-only serving | Allows API startup against an indexed DB without original files | Low-medium | Split artifact-directory settings from ingestion dataset validation; validate dataset only for workflows that need it |
| Reindex on full effective embedding-input changes | Fixes stale vectors after title/path metadata changes | Medium | Recompute/version effective input hashes for existing chunk vectors; record metadata version or input-builder signature; rebuild mismatches incrementally |
| Repair test portability and add CI | Produces trustworthy regression signals | Medium-high | Separate pure tests from pgserver module skips; Linux DB service with deployed extension versions; optional explicit OCR/model tests; no automatic billed tests; run lint and hygiene in CI |
| Verify hosted generation intentionally | Establishes citation behavior, quality, latency and actual usage | Medium | Authorized live smoke tests plus human-reviewed held-out questions; record model/account/config, costs and failure modes; avoid treating extractive results as LLM accuracy |
| Add DB backup/restore and deployment verification | Protects conversation/corpus state | Medium-high | Tested backups, restore drills, migration/extension startup checks, API packaging and readiness probes; document local versus deployed versions |
| Add request idempotency and robust persistence semantics | Prevents duplicate paid turns after retries | Medium-high | Unique client request key per conversation, transactional request/result records, safe retries around completion; serialize final message identity consistently |
| Strengthen cleanup/connection recovery | Avoids leaked/broken shared resources and post-generation loss | Medium | Context-managed initialization/finally cleanup, pool/reconnect policy, classify persistence errors, test provider success followed by DB failure |

### 16.5 Medium priority: throughput and maintainability

| Improvement | Impact | Complexity | Recommended technical approach |
|---|---|---|---|
| Reduce lock scope and add measured concurrency | Better latency under concurrent users | High | Per-request pooled DB connections, separate inference/provider synchronization, bounded async provider calls; preserve conversation ordering |
| Token-aware input admission | Prevents silent long-query truncation and context overflow | Medium | Count final prefixed queries and total generation messages with appropriate tokenization; budget history/wrappers/output; reject or summarize over-budget input explicitly |
| Batch context/metadata reads and SQL pagination | Reduces N+1 queries and corpus-wide library reads | Medium | Fetch sections/neighbors in groups; filter/order/page documents in SQL; add measured indexes such as file+section access paths |
| Resolve duplicate lexical backends | Simplifies deployment and reduces unused index overhead | Medium | Benchmark SQL BM25 on the intended image versus bm25s; select one primary backend; remove or clearly optionalize unused extension requirements |
| Coordinate builds/migrations/activation | Reduces concurrent-run races | Medium | Advisory locks/job records per corpus/set, conflict-safe vector insertion, revalidation before activation, concurrent index builds where appropriate |
| Harden metadata edits | Prevents wrong JSON types and failed downstream filters | Low-medium | Per-field type/schema validation, year/DOI/author checks, semantic validation of manual overrides, clear audit entries |
| Improve metrics and labels | Makes tuning conclusions more defensible | Medium-high | Human-reviewed held-out passage/paper labels, align recall names/denominators, ablate title-prefix leakage, evaluate retrieval and generation separately |
| Add observability and readiness separation | Makes failures and saturation visible | Medium | Queue/service/provider latency, cache freshness, active generation, failure counters; separate liveness/readiness; avoid probes waiting behind long generation |
| Stream corpus/index work | Reduces peak memory as data grows | Medium | Server-side cursors/keyset batches, on-demand input token counting, bounded report/profiling memory; replace all-pairs duplicate candidates with LSH only when scale requires it |
| Bound extractive request recording | Prevents memory/privacy accumulation in offline API mode | Low | Disable `.calls` outside tests or keep a bounded/redacted ring buffer |

Long user queries are capped in characters but are not prevalidated against the query embedder's final token limit. Sentence-transformer inference can truncate based on its model configuration, so ingestion's careful no-overlong-input policy should also be applied to queries.

### 16.6 Low priority or conditional enhancements

| Improvement | Impact | Complexity | Recommended technical approach |
|---|---|---|---|
| Build the planned frontend after API readiness | Improves researcher usability | High | Chat/library/paper views, safe Markdown, evidence/citation popovers, explicit precision/warnings, tested PDF-serving boundary |
| Add public SSE only after correctness/transport tests | Improves perceived latency | Medium-high | Distinguish provisional text from final validated citations/status; define cancellation and final-event contract |
| Add LangGraph checkpoints only for a concrete recovery need | Enables resumable long workflows | High | Durable checkpointer/thread identity, serialized state, replay-safe model/storage effects, idempotency and retention; do not merely enable saver on side-effecting nodes |
| Revisit reranking/HyDE/agentic search based on evidence | Could improve difficult query classes | Medium-high | Pre-register gain/cost criteria; compare held-out labels; keep existing baseline and ablations |
| Refresh documentation dates/names and remove stale claims | Reduces onboarding confusion | Low | Reconcile README, original diagrams, service parameters and generated report provenance; retain chronological decisions rather than rewriting history |

### 16.7 Focused acceptance criteria for the next engineering iteration

1. A clean supported environment can install declared capabilities and start read-only serving with DB/artifact settings, without needing a source PDF directory.
2. Changing each exposed retrieval setting changes the actual constructed runtime configuration in a test.
3. Corpus and metadata updates either refresh served indexes coherently or are blocked until the active generation is replaced.
4. A client retry with the same idempotency key does not create duplicate paid/stored turns.
5. Authentication tests prove one user cannot inspect another user's messages/citations when multi-user mode is introduced.
6. Quality reporting separates relevant retrieval, valid citation mapping, lexical support, human/entailment quality and abstention; no single overloaded "accuracy" number.
7. CI covers pure graph tests even without model weights, and DB tests run against a known supported server/extension combination.

## 17. Interview-ready explanations

These versions describe the implemented backend and its limits consistently. The time labels are approximate spoken lengths, not exact timing guarantees. Do not claim personal authorship, production deployment or benchmark ownership unless it is true for the speaker.

### 17.1 Thirty-second elevator pitch

Mr Proffessor is a research question-answering backend for a fixed collection of AI-safety papers. It combines semantic and keyword search, then generates answers tied to paper versions, passages and pages. Its main engineering focus is traceability: PDF block provenance survives chunking and retrieval into validated citations. Question answering runs through LangGraph. The backend works with an offline stand-in; live answer quality and the planned frontend remain unverified or unfinished.

### 17.2 One-minute introduction

Mr Proffessor addresses a practical research problem: finding and comparing evidence across many technical PDFs without losing where a claim came from. The recorded corpus contains 212 AI-safety papers. The ingestion pipeline extracts blocks with page coordinates, applies quality checks and fallback parsing, preserves scientific notation, and creates section-bounded parent and child chunks.

Child chunks receive local CPU embeddings stored in PostgreSQL with pgvector. At query time, semantic search and a research-aware BM25 index are combined through reciprocal rank fusion. A LangGraph workflow handles follow-up rewriting, retrieval, evidence construction, generation, citation validation and optional conversation storage.

The important distinction is between citation structure and correctness. The system checks that citations refer to real evidence and valid pages, and adds lexical claim-support warnings. That is useful traceability, but it is not proof that every generated explanation is correct. There is a JSON API; the research frontend and live quality evaluation are still outstanding.

### 17.3 Three-minute technical explanation

The project is organized around the idea that a RAG answer is only inspectable if provenance survives every stage. It starts with a local, read-only PDF dataset rather than an upload endpoint. Discovery hashes source files, detects unsupported and duplicate content, and decides whether parser or chunker changes require reprocessing.

Extraction uses PyMuPDF structured blocks for geometry and fonts, with plain text as a quality reference. Pages with serious structured-text loss or fragmentation can fall back to pypdf or plain extraction. Image-only pages have a selective OCR path. Normalization is conservative: targeted Unicode fixes and NFC preserve mathematical notation. Sections come from outlines where possible, with canonical and font/numbering heuristics as fallback.

The chunker keeps section boundaries and typed tables/captions. It creates smaller retrieval children and larger parents, storing block ordinals and page ranges. PostgreSQL holds the corpus and provenance. Embedding uses a pinned 384-dimensional BGE model on CPU. Vector sets carry model/config identity, and a cache keyed by the exact model input avoids recomputing unchanged passages after chunk IDs change. Indexing commits each batch, and a validated set is activated transactionally.

Online retrieval combines pgvector cosine search with local BM25. A shared filter plan keeps metadata restrictions consistent. Selective paper filters use exact search; broad searches use HNSW with an exact fallback if too few rows are returned. RRF combines ranks without pretending cosine and BM25 scores share a scale. Duplicate text is collapsed, a per-paper cap improves breadth, and neighboring chunks restore context.

LangGraph orchestrates input validation, follow-up rewriting, task-specific retrieval, evidence building, generation, citation checking and storage. The LLM adapter preserves native citation attachments. The validator checks evidence indices, cited block ranges, source IDs, paper membership and pages. It also reports lexical claim-support and number mismatches. A response with no valid citations cannot remain answered.

The main trade-offs are local simplicity versus concurrency and stronger correctness guarantees. One process lock serializes API work, including provider waits. The graph has no durable checkpointer. Citations can be structurally valid without proving entailment, and benchmark labels are not a human-held-out gold set. Current tests validate backend and graph behavior, while live Claude answer quality, production deployment and the frontend still need dedicated verification.

### 17.4 Five-minute architectural walkthrough

I would explain the architecture as three workflows sharing one database: corpus preparation, vector indexing and online answering. That separation matters because the expensive PDF/model preparation should be repeatable without becoming part of every user request.

In corpus preparation, discovery walks an external read-only directory, identifies modern arXiv IDs and hashes file bytes. It records duplicates, unsupported files and failures rather than silently dropping them. An unchanged file with the same parser/chunker identity can skip processing. Jobs run in a bounded process pool; database writes stay in the main process.

The PDF stage is designed around failure evidence from the corpus. PyMuPDF structured blocks provide coordinates, font/style data and native order. Plain text gives a reference character count. Structured loss or fragmentation triggers a fallback choice; high-garbage pages are flagged. OCR is page-selective rather than applied to entire born-digital documents. Captioned tables become explicit units, with covered cell blocks preserved as provenance. Raw text remains available beside normalized text.

The next stages normalize scientific text conservatively and reconstruct a section tree. Chunking operates within a section, keeps equations with explanatory prose where possible, splits oversized paragraphs/tables, and emits retrieval children plus context parents. Every chunk retains source block ordinals and parser page ranges. Registry metadata, PDF metadata and inferred fields remain distinguishable. The ingested PDF version is separate from the latest arXiv version, which prevents a citation from claiming newer content than the bytes actually indexed.

Indexing uses a pinned local BGE sentence-transformer. The embedding set includes model revision, dimensions, normalization and input-template identity. Changing these settings creates a new set rather than mixing vectors. A content-addressed input cache survives regenerated chunk IDs. New inputs are length-sorted and encoded in batches; shapes, finite values and norms are checked. Each batch is a transaction, and activation requires a validated set and HNSW index. Old sets remain available until explicitly pruned.

For online answering, FastAPI validates a JSON request and invokes the LangGraph assistant. A conversation-dependent question may be rewritten into a standalone search query, while generation still receives the original question and bounded history. Different tasks construct different search plans: a summary retrieves overview, methods, results and limitations; a comparison can retrieve each named paper separately.

Within each search, dense and BM25 retrieval execute sequentially under the same filter plan. Dense search switches to a selective exact path for small paper sets; otherwise it uses HNSW. The lexical tokenizer preserves terms such as model names and variable-like identifiers. RRF fuses rankings, duplicate hashes collapse repeated content, and a paper cap reduces domination by one long paper. Context expansion brings neighboring section chunks back together.

Evidence construction merges overlapping IDs, applies a soft budget and maps passages to parser blocks where possible. The provider sees native search-result blocks. After generation, citation validation checks the evidence index, block range, text, source identity and database pages. Claim-level lexical checks flag missing support, but they do not establish scientific truth or semantic entailment. Invalid citations are removed from the citation list; the answer body can still require careful interpretation.

Finally, a shared finish node returns a typed response and optionally stores the user/assistant pair, citation snapshots and retrieval trace in one transaction. The graph is synchronous and has no durable checkpointing. The current API also uses one connection and a process-wide lock, so it is designed for local use rather than high concurrent throughput.

I would close by separating evidence from aspiration: the repository records retrieval and extractive structural benchmarks, and the graph/API tests pass. It does not yet establish live LLM answer quality, secure multi-user access, a working frontend, or a verified production deployment. The next priorities are configuration/dependency reproducibility, coherent index refresh, independent quality evaluation and bounded authenticated serving.

### 17.5 Detailed explanation for a senior engineer

The strongest design decision is making data lineage explicit across transformations. Corpus identity is file-hash based, parser/chunker output identities are versioned, embeddings carry their exact model-input hash, and answers expose source IDs plus parser-derived pages. These identities solve different problems and should not be collapsed into a single content hash.

The relational model distinguishes papers from file versions, pages/blocks from chunks, and model sets from vector rows. A composite embedding-set/dimension FK and a vector-dimension check prevent incompatible representations. A partial unique index enforces one active model set. Per-set partial HNSW expression indexes let a new representation be built beside an existing one. Activation is transactional, but loaded retrievers capture the active set, so deployment needs an explicit refresh protocol after activation.

Ingestion and indexing use autocommit plus explicit transaction boundaries to make checkpoints real. Same-file reprocessing replaces derived rows, and cache keys based on full model input let new chunk IDs reuse old computations. The weak points are concurrent builders, incomplete metadata-driven invalidation and a lack of answer-wide snapshot isolation during corpus updates. The application lock only coordinates one API process.

Retrieval has a good inspectability model: stage-ranked IDs become hydrated candidates carrying all scores/ranks, and the same FilterPlan applies to lexical and dense paths. RRF avoids arbitrary raw-score addition. The 150-candidate hydration bound, exact hash dedupe, optional rerank head, cap and context expansion are explicit and individually testable. However, local BM25 is a startup snapshot with corpus-wide scoring/masking, and its deployment does not use the SQL BM25 index that the infrastructure still builds.

Generation separates the standalone retrieval question from the original user question and separates native citation structure from generated prose. That is preferable to trusting model-written page numbers. The validator's guarantees are deliberately narrower than entailment: it checks the supplied evidence and DB membership/page constraints, then applies lexical overlap. Its `grounded` flag permits weak or unchecked marker units under some conditions, while status can remain answered despite unsupported sentences. A production policy should define stronger acceptance behavior and test adversarial marker/number cases.

LangGraph currently adds explicit control flow with fresh typed state but no durability, replay or parallelism. Enabling checkpoints later would require reconsidering serializable state and the non-idempotent finish side effect. Before adding more agentic complexity, I would unify configuration, separate read-only serving settings from dataset validation, introduce request idempotency and coherent corpus generations, and measure live generation and queueing. The current code is an inspectable research backend, not a finished multi-tenant service.

### 17.6 HR or managerial explanation

Mr Proffessor is a backend that helps readers explore a collection of AI-safety papers through questions, summaries and comparisons. It reduces the effort of finding relevant passages and keeps references to the papers and pages behind an answer.

The engineering focus is making the result inspectable: the system records how documents were processed, where passages came from and whether the returned citations match stored evidence. It also supports follow-up conversations and developer tools for measuring search behavior.

The backend and its automated checks exist. The user interface, secure multi-user access and live answer-quality evaluation are still future work, so I would present it as a substantial research prototype rather than an already deployed product.

### 17.7 Resume-ready description and bullets

**Description:** Mr Proffessor — Python research RAG backend with LangGraph orchestration, PostgreSQL/pgvector hybrid retrieval, and provenance-aware citation validation.

Choose bullets only for work actually performed by the resume owner:

- Implemented section-aware PDF ingestion with extraction quality gates, fallback parsing and parent/child chunks retaining block-level provenance and page ranges.
- Built versioned local embedding/indexing workflows with exact-input vector caching, transactional batch checkpoints and validated HNSW-set activation.
- Combined semantic search and research-aware BM25 using reciprocal rank fusion, shared metadata filters, duplicate collapse and per-paper result caps.
- Orchestrated question answering with LangGraph, including follow-up rewriting, task-specific retrieval, insufficient-evidence exits and conversation persistence through a FastAPI JSON API.
- Added native citation mapping and structural validation against stored paper/chunk/page evidence, with lexical support warnings and scripted/offline regression tests.

Optional measured bullet, only with the stated qualification: “Evaluated hybrid retrieval on a 90-query development set; the recorded selected configuration achieved paper-level MRR@10 0.9605 using final chunk positions, with capped paper coverage@10 0.8692.” These labels are not human-held-out gold, and the values are historical pre-LangGraph results. Do not rephrase them as “96% answer accuracy,” production uptime, live Claude quality, or a percentage improvement unsupported by an explicit baseline calculation.

## 18. Documentation reconciliation and uncertainties

### 18.1 Reconciled discrepancies

| Existing statement / impression | Source-based interpretation |
|---|---|
| Project called Research-Paper RAG / distribution `rag-papers` | Current display name Mr Proffessor, distribution `mr-proffessor`; `rag_papers` imports and existing DB/Compose identifiers retained |
| README checks section says no question-answering application exists | Stale: API, retrieval, generation and LangGraph assistant exist |
| Architecture banner says only schema/scaffolding implemented | Historical banner; later phases and source contain full backend implementation |
| Architecture diagram shows React SPA and SSE | Plans only; current routes return completed JSON, no frontend source |
| Custom framework-free orchestration | Superseded by current LangGraph StateGraph; retrieval/LLM adapters remain custom |
| No LangChain-related dependency anywhere | No application LangChain chain API use, but LangGraph resolves `langchain-core` transitively |
| BM25 is pg_textsearch with FTS fallback | Runtime primary BM25 is local `bm25s`; FTS is explicitly selectable; SQL extension/index remains optional infrastructure |
| Candidate generation is parallel | Actual dense/lexical/subquery/task loops are sequential |
| Iterative HNSW filtering is used | Not configured; selective exact and fewer-than-K exact fallback are implemented |
| NFKC normalization / structure before normalization | Production order is extraction -> classification -> NFC/targeted normalization -> structure -> chunk |
| OCR requires 50% image coverage or is entirely disabled | Current GateConfig uses 10% image coverage and selective OCR for low-text pages; profiling thresholds can differ |
| High garbage always triggers fallback | Actual code flags/warns; fallback condition is structured loss or fragmentation |
| References, appendix and template all excluded by default | Current retrieval excludes reference and template, retaining appendices |
| Equation blocks always become standalone chunks | Usually appended to preceding text units; schema allows types not necessarily emitted independently |
| Setting every retrieval variable in `.env` tunes API behavior | Many are parsed but not mapped into RetrievalConfig; `RAG_LLM` is read from process environment |
| Six history turns for every stage | Generation loads six turn pairs; rewrite then uses last six messages with per-message character truncation |
| 12k evidence budget is strict complete model budget | Stored-token heuristic, first evidence unit always included, wrapper/history not counted |
| Verified citation implies true/supported claim | Verified means structural mapping passed; lexical support is not entailment and status can still carry warnings |
| Chunk source IDs are permanently stable | Stable for stored chunk identity; force-reprocessing can regenerate IDs |
| New file versions automatically delete all previous chunks | Prior files are deactivated but retained; same-hash reprocessing replaces that file's derived rows |
| LangGraph provides persistence automatically here | No checkpointer configured; conversations use existing SQL store; no graph replay |
| Reported p50 measures current LangGraph/live LLM | Historical retrieval/extractive measurements; live/current graph overhead is not established |
| Earlier 214-pass suite proves this environment passes everything | Fresh review run: 154 passed, 3 environment failures, 6 skipped |

This document resolves the interpretation; other project files were deliberately not edited during this documentation-only task.

### 18.2 Explicit uncertainties and missing evidence

- The current database contents, source PDFs and production deployment were not accessible through a working verified service in this review. Committed corpus/benchmark artifacts are historical evidence.
- Live Anthropic model/account compatibility, native citation quality, refusals, end-to-end latency and cost remain unverified. The configured identifier and beta fallback string are source facts, not a provider availability guarantee.
- There is no human-reviewed held-out answer benchmark, entailment judge implementation/result, load test, model-calibration study or adversarial security test sufficient to certify correctness/security.
- No numerical test coverage, production SLO, user count, usage volume or deployment history can be inferred from unit tests and local reports.
- Dependency versions are not locked. A fresh installation may behave differently; no guarantee is made that the entire declared version range is supported.
- The earlier project rationale includes hardware and WSL limitations. This review confirms repository state and current test constraints, not every historical machine condition or business decision.
- No repository license file, automated compliance audit, backup/restore proof or remote release pipeline was found in the relevant source inventory. Their existence elsewhere would require additional evidence.
- Mermaid diagrams in this document describe source-derived relationships. Their fences and structure were checked; no rendered-diagram/PDF export is claimed without a renderer.

### 18.3 Maintenance guidance for future readers and AI agents

Start from `pyproject.toml`, `api.build_services`, `ResearchAssistant.ask`/`_build_graph`, `RetrievalPipeline.search`, the three CLI `main` functions and the migrations. Use the current source before older phase prose. When changing a behavior, update its tests, configuration wiring, this summary and the relevant decision record; keep measured reports labeled with their original workload/date instead of silently carrying metrics across new configurations.

For new graphs/checkpoints, explicitly identify which state is persisted, which node effects may repeat, and how a request is deduplicated. For corpus/model updates, identify the active generation and refresh readers coherently. For new claims of quality, name the judgment source, denominator, metric implementation and timing boundary. Do not turn a library capability or roadmap item into an implemented project feature.

## 19. Final executive summary

Mr Proffessor implements an inspectable research RAG backend over a recorded corpus of 212 AI-safety papers. It prepares PDFs with page-level extraction checks, metadata provenance and section-aware chunks; indexes child passages with local embeddings and BM25; and answers questions through a LangGraph workflow exposed by FastAPI.

Its most significant contributions are the evidence lineage from PDF blocks to citations, explicit separation of ingested file version from registry metadata, versioned embedding sets with reusable content-addressed vectors, filter-consistent hybrid retrieval and structured citation/claim diagnostics. The architecture favors traceability and measured local choices over a generic black-box RAG chain.

Its maturity is a substantial local research/development backend. Current graph/API tests pass, and historical corpus/retrieval/structural evaluation artifacts exist. The reviewed full suite is not completely green in this environment, real database integration tests are skipped, and live Claude answer quality has not been established. The frontend, public streaming, secure multi-user controls, automated deployment and operational safeguards are unfinished or absent.

The largest limitations are semantic validation weaker than the apparent answer labels, environment/configuration drift, stale-index risks during updates, serialized serving and missing identity/resource controls. With coherent configuration, reproducible environments, independent quality evaluation, explicit index generations and bounded authenticated serving, the existing modular backend is a useful foundation for a research assistant that readers can audit. That potential should be distinguished from capabilities already demonstrated.

## Appendix A. Navigation by operational question

| Question | First implementation to inspect |
|---|---|
| Why will the API not start? | [build_services (app.py:63)](src/rag_papers/api/app.py#L63), [load_settings (config.py:49)](src/rag_papers/config.py#L49), [RetrievalPipeline.warm_up (pipeline.py:97)](src/rag_papers/retrieval/pipeline.py#L97) |
| What does LangGraph actually execute? | [ResearchAssistant._build_graph (orchestrator.py:131)](src/rag_papers/generation/orchestrator.py#L131), [AnswerState (orchestrator.py:88)](src/rag_papers/generation/orchestrator.py#L88) |
| Why was a question rejected or abstained? | [ResearchAssistant._check (orchestrator.py:182)](src/rag_papers/generation/orchestrator.py#L182), [ResearchAssistant._retrieve (orchestrator.py:257)](src/rag_papers/generation/orchestrator.py#L257), [ResearchAssistant._build_evidence (orchestrator.py:324)](src/rag_papers/generation/orchestrator.py#L324) |
| Why is the wrong paper retrieved? | [QueryProcessor.process (query.py:144)](src/rag_papers/retrieval/query.py#L144), [compile_filters (filters.py:56)](src/rag_papers/retrieval/filters.py#L56), [RetrievalPipeline.search (pipeline.py:108)](src/rag_papers/retrieval/pipeline.py#L108) |
| Why is a page missing/degraded? | [extract_pdf (extract.py:281)](src/rag_papers/ingest/extract.py#L281), [build_structure (structure.py:274)](src/rag_papers/ingest/structure.py#L274), [collect (report.py:33)](src/rag_papers/ingest/report.py#L33) |
| Why are citations inaccurate or rejected? | [_passages (evidence.py:105)](src/rag_papers/generation/evidence.py#L105), [_check (validate.py:152)](src/rag_papers/generation/validate.py#L152), [recheck (evaluate_generation.py:45)](scripts/evaluate_generation.py#L45) |
| How do I trace a chunk to raw text? | [cmd_inspect (__main__.py:92)](src/rag_papers/ingest/__main__.py#L92), [main (audit_chunk_provenance.py:29)](scripts/audit_chunk_provenance.py#L29) |
| Why did indexing skip/fail a chunk? | [_candidates (indexer.py:103)](src/rag_papers/index/indexer.py#L103), [check_chunk (inputs.py:26)](src/rag_papers/index/inputs.py#L26), [check_storage (verify.py:25)](src/rag_papers/index/verify.py#L25) |
| How are errors mapped to clients? | [AnthropicLLM._call (llm.py:145)](src/rag_papers/generation/llm.py#L145), [problem (app.py:93)](src/rag_papers/api/app.py#L93), [create_app (app.py:100)](src/rag_papers/api/app.py#L100) |
| Where are conversation data and raw queries stored? | [ConversationStore.add_turn (conversation.py:79)](src/rag_papers/generation/conversation.py#L79), [db/migrations/0007_answers.sql](db/migrations/0007_answers.sql#L1) |

## Appendix B. External references used narrowly in this review

Project behavior is established by local source. These official references explain relevant library mechanisms; they do not prove this project configured every available capability.

- [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence): checkpointers/stores require explicit configuration; current assistant compiles without them.
- [pgvector](https://github.com/pgvector/pgvector): vector indexes and iterative filtered scans; current code uses exact-path/fallback logic rather than configuring iterative scans.
- [FastAPI process workers](https://fastapi.tiangolo.com/deployment/server-workers/): worker processes replicate serving resources; actual project memory/capacity must be measured.
- [Anthropic search-result blocks](https://platform.claude.com/docs/en/build-with-claude/search-results): citation-enabled supplied evidence; external model/account behavior still requires a live test.
