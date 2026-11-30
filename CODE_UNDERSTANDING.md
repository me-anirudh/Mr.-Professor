# Mr Proffessor - Code Understanding

Permanent technical explanation of this codebase. It documents **only what
exists**. Anything not built yet is marked **Not yet implemented**. Update it
in the same commit as any change it describes.

_Last updated: 2026-11-17 (end of Phase 2)._

## 1. Project purpose

A retrieval-augmented generation (RAG) system for asking questions over a
corpus of about 212 AI-safety research papers. Answers must be grounded in
the papers and cite them.

## 2. Repository configuration (implemented)

| File | Purpose |
|------|---------|
| `.gitignore` | Keeps secrets, environments, caches, PDFs/datasets, `data/*`, vector stores, DB/index files, model weights, eval outputs and logs out of Git. Directory patterns that could clash with source package names are root-anchored (`/models/`, `/build/`, `/logs/`, ...). |
| `.gitattributes` | LF line endings for all text (CRLF for Windows scripts). PDFs, images and weights are treated as binary. |
| `.env.example` | Template for `.env`. Lists every environment variable with placeholders, never real values. |
| `data/README.md` | Defines `data/` as the git-ignored, reproducible workspace for generated artifacts. |
| `Decisions.md` | Chronological engineering decision log, one entry per commit. |

## 3. Python project and tooling (implemented)

- **Language/runtime:** Python 3.11 (`requires-python >=3.11,<3.13`). The
  virtual environment lives in `.venv/` and is git-ignored.
- **Packaging:** `pyproject.toml` (setuptools, `src/` layout). The package is
  `rag_papers` in `src/rag_papers/`. It has no runtime dependencies yet.
- **Dev tools:** the `dev` extra installs `pytest` and `ruff` (lint rules
  E, F, W, I, B, UP, S; line length 100).

| Path | Purpose |
|------|---------|
| `src/rag_papers/__init__.py` | Package marker and `__version__`. No functionality yet. |
| `scripts/check_repo_hygiene.py` | Pre-commit gate (stdlib only). Reads the **staged** content of every indexed file and exits 1 on any of: `.env*` other than `.env.example`; PDF, database, index, weight or key files; files in env/cache dirs; anything under `data/` except its README; files over 1 MB; high-confidence secret patterns. |
| `tests/test_smoke.py` | Checks that the package imports. |
| `tests/test_repo_hygiene.py` | Tests the hygiene checker in temporary git repos, plus regression tests of `.gitignore`. Fake secrets in this file are split into concatenated strings so the scanner doesn't flag the file itself. |

### Standard checks (run before every commit)

```bash
.venv/Scripts/python -m ruff check .
.venv/Scripts/python -m ruff format --check .
.venv/Scripts/python -m pytest
.venv/Scripts/python scripts/check_repo_hygiene.py   # after staging
```

### Configuration: `src/rag_papers/config.py` (implemented)

`load_settings()` returns a frozen `Settings(dataset_dir, data_dir,
log_level)`. Values are read from `.env` in the repo root and overridden by
real environment variables. It raises `SettingsError` in these cases:

- `DATASET_DIR` is unset, a `<placeholder>`, or missing on disk.
- `DATASET_DIR` is inside the repository.
- `DATA_DIR` is inside the dataset.
- `LOG_LEVEL` is invalid.

A relative `DATA_DIR` resolves from the repo root.
`Settings.profile_dir = data_dir / "profile"` is where Phase 1 profiling
output goes.

Dependency groups in `pyproject.toml`:

- core: `python-dotenv`
- `profiling` extra: PyMuPDF, pymupdf4llm, pypdf, numpy, scikit-learn,
  defusedxml
- `parser-eval` extra: Docling, used only for the sampled parser comparison
- `dev` extra: pytest, ruff

Install for Phase 1 work with `pip install -e ".[dev,profiling]"`.

### Dataset profiling (Phase 1): `src/rag_papers/profiling/`

The package is read-only with respect to the dataset. The CLI is
`scripts/profile_dataset.py <stage|all>`. Output goes to
`data/profile/` (git-ignored).

| Module | Stage | Output | What it does |
|--------|-------|--------|--------------|
| `inventory.py` | `inventory` | `inventory.json`, `inventory.csv`, `inventory_summary.json` | Walks every file without following symlinks. Records size, SHA-256, magic-byte type (never trusts the extension), PDF header version, `%%EOF` presence, open success in **both** PyMuPDF and pypdf, page count (and any disagreement between the two), encryption, arXiv ID/version parsed from the directory name, and errors. The summary has the extension and type distribution, valid vs invalid counts, size stats, directory organisation (sub-dirs, empty dirs, files per dir, non-arXiv dir names) and exact-duplicate groups by hash. |

| `pdf_profile.py` | `profile` | `documents/<id>.json` (per-doc profile + per-page detail), `text/<id>.txt` (PyMuPDF plain text with `<<<PAGE n>>>` markers), `profile_run.json` | One pass of `page.get_text("dict")` per page, plus image info and vector-drawing counts. Runs in a process pool: about 60 s for the corpus on 22 cores. |

| `arxiv_meta.py` | `arxiv` | `arxiv_metadata.json`, raw Atom responses in `arxiv_raw/` | Fetches registry metadata for every arXiv ID: title, authors, abstract, published/updated dates, latest version, primary and all categories, DOI, journal_ref, comment. Batches of 50, at least 3.1 s apart, User-Agent `rag-papers-dataset-profiler/0.1` (no personal data). Raw responses are cached, so re-runs are offline. XML is parsed with `defusedxml`. TLS uses a verified `certifi` context, because the python.org Windows build doesn't read the OS certificate store. |

| `duplicates.py` | `duplicates` | `duplicates.json` | Exact duplicates come from the inventory hashes. Near-duplicates are measured with word 5-gram shingles (blake2b, 64-bit). Every pair gets Jaccard and **containment** (overlap divided by the smaller document), and normalised title similarity. A pair is listed if containment ≥0.3 or title similarity ≥0.8. The stage also records the most-overlapping partner per document, plus a boilerplate report: the share of each document's 8-grams found in more than 3 documents, and known templates such as the NeurIPS checklist. Per-document `quality_flags` cover missing bibliography, non-academic structure, short length, fragmentation, structured-text loss, garbage glyphs, low word plausibility, image-only pages, truncated streams, missing arXiv stamp, and older-than-latest arXiv version. Nothing is deleted. |
| `domain.py` | `domain` | `domain.json` | Analyses body text before the last bibliography heading. **Verified** outputs: arXiv registry categories, plus document frequencies of literal matches against curated lists of model families, organisations, benchmarks/datasets and methods. **Inferred** outputs: auto-discovered "X benchmark/dataset" candidates (noisy), top 2–3-gram phrases by document frequency, and TF-IDF (1–2-grams) + KMeans clusters with k chosen by cosine silhouette over 6–14 (`random_state=42`), each with top terms and representative titles. |

**`pdf_profile.py` fields**

- **Metadata**, with the source noted per field:
  - PDF Info dictionary: `pdf_meta_*`
  - arXiv margin stamp: `arxiv_stamp_{id,version,category,date}`
  - heuristics: `title_heuristic` (largest font on page 1),
    `abstract_heuristic`, `dois_first_pages`, `venue_signals_page1`,
    `keywords_line`
- **Structure:**
  - PDF outline (`has_outline`, `outline_titles`)
  - font-based `detected_headings`: a line is a heading if it is larger than
    the body font, or bold *and* numbered or canonical. Bare section numbers
    are merged with the title on the same baseline. Title-block lines before
    "Abstract" are skipped.
  - `sections_present`, mapped to canonical names by `canonical_section()`
    after NFKC normalisation, which folds ligatures
  - `academic_structure`: at least 3 of abstract / introduction /
    references / conclusion-or-discussion
  - an appendix counts as present if headed material follows the
    bibliography
- **Content:**
  - caption counts for figures, tables, algorithms and listings
  - embedded images and vector-drawing ops
  - math-font character ratio, math Unicode count, numbered display
    equations
  - monospace ratio (a proxy for code and prompt transcripts)
  - footnote pages, URLs, GitHub links
  - references: style (numeric `[n]`, bracketed label, or author-year
    counted by hanging indent), estimated entries, pages, and whether
    content follows
- **Quality:**
  - page class: `text`, `image_only` (fewer than 50 chars and at least 50%
    image coverage), or `blank_or_minimal`
  - document class: `digital`, `mixed`, `scanned`, or
    `scanned_with_ocr_layer` (via GlyphLessFont)
  - garbage glyphs (U+FFFD, private-use and control characters)
  - ligatures, detached diacritics, line-end hyphenation
  - plausible-word and English stopword ratios
  - `fragmented_pages`: more than 50% single-character lines, i.e.
    glyph-by-glyph text
  - `structured_text_loss_pages`: pages where MuPDF's structured `dict`
    output has fewer than half the characters of plain `get_text()`
    (`page_detail[].dict_chars` vs `chars`)
  - two-column pages, reading-order backtracks, repeating header/footer
    lines
  - captured `mupdf_warnings`
- **Untrusted content:** `injection_like_phrases` counts prompt-injection
  or jailbreak strings. They are measured, never acted on.

Tests use synthetic PDFs built by `tests/conftest.py::make_pdf`. No real
papers are used in tests.

### Parser comparison (Phase 1 experiment)

- **`scripts/compare_parsers.py`** runs five extractors on an 8-paper sample:
  pypdf, PyMuPDF `get_text()`, PyMuPDF `sort=True`, pymupdf4llm
  (Markdown) and Docling (Markdown, OCR off, table structure on).
  - The sample IDs and the reason for each are in `SAMPLE`; each paper
    represents one risk factor.
  - Each extractor gets the same first ≤40 pages.
  - Outputs go to `data/profile/parser_eval/<parser>/<id>.{txt,md}`, plus
    `results.json`.
  - `--parsers` and `--only` restrict the run.
  - The script is incremental: results merge into the existing
    `results.json`.
- **`src/rag_papers/profiling/extraction_eval.py`** holds the
  parser-agnostic metrics. Ground truth comes from outside the parser under
  test:
  - **Outline titles:** heading text recall, Markdown heading recall, and
    heading order.
  - **Geometric two-column order** (`column_order_score`): paragraph
    openings ordered left column then right column from block coordinates,
    built in `compare_parsers.column_reference`.
  - **Intrinsic counts:** Markdown tables (GFM header + delimiter row),
    Docling `<!-- formula-not-decoded -->` placeholders, single-character
    line ratio, plausible-word ratio, margin-noise lines (matched against
    the profile's repeating header/footer patterns), bibliography year
    mentions, and U+FFFD count.

### Reports: `report.py` + `report_markdown.py` (`report` stage)

`write_reports(profile_dir, docs/dataset, docs/DATASET_PROFILE.md)` produces
all committed reports from the `data/profile/` outputs. Every number is
computed, and the output is deterministic: no timestamps, stable ordering.

| Committed file | Content |
|----------------|---------|
| `docs/DATASET_PROFILE.md` | Human report with 13 sections plus reproduction steps. Narrative interpolates computed values; manual-inspection statements are marked *(inspected)* and name the document and page. |
| `docs/dataset/manifest.json` | One record per paper. Field prefixes give provenance: `registry_*` (arXiv API), `pdf_*` (read from the file), `heuristic_*`, `inferred_*`. Abstracts are cut to a 200-character snippet. Also carries quality flags. |
| `docs/dataset/inventory.csv` | Per-file size, SHA-256, type, PDF version, `%%EOF`, opens in PyMuPDF/pypdf, pages, validity, errors. |
| `docs/dataset/extraction_quality.csv` | Per-document quality, structure and content metrics (38 columns). |
| `docs/dataset/corpus_summary.json` | Corpus-level aggregates used by the Markdown report. |
| `docs/dataset/parser_comparison.json` | Raw parser-comparison metrics. |
| `docs/dataset/domain_summary.json`, `duplicates_summary.json` | Domain analysis and duplicate/boilerplate/quality-flag results. |

`tests/test_report.py` builds a 9-paper synthetic corpus end to end. It
asserts:

- IDs and SHA-256s are consistent across manifest, inventory and quality
  CSV.
- All 13 required sections are present.
- A second run is byte-identical.
- Every file is under 1 MB.
- No body text leaks into any report.

### Evaluation utilities (Phase 2): `src/rag_papers/evaluation/metrics.py`

These are pure functions, reused by experiments now and by the RAG
evaluation harness later. A ranking is a list of ids, best first, with
1-based ranks.

- **Ranking metrics:** `recall_at_k`, `reciprocal_rank` (optionally cut at
  k) and `first_relevant_rank`.
- **`rrf(rankings, k=60)`:** Reciprocal Rank Fusion. Ties are broken by best
  input rank, then by id, so the output is deterministic.
- **`summarize(per_query)`:** returns R@1, R@5, R@10 and MRR@10.

Tested in `tests/test_eval_metrics.py`.

### Retrieval benchmark (Phase 2 experiment, not the production pipeline)

**`scripts/benchmark_retrieval.py <bm25|dense|rerank> [--models …] [--limit N]`**

- **Labels:** silver labels from the arXiv registry. Each paper's registry
  title and abstract are queries whose relevant document is that paper.
- **Indexed text:** page 2 up to the last bibliography heading. Page 1 is
  excluded so the printed abstract can't match itself.
- **Chunks:** 250-word windows, at most 6 per paper.
- **Stages:**
  - `bm25`: bm25s with an English stemmer.
  - `dense`: sentence-transformers on CPU, normalised embeddings,
    `trust_remote_code=False`, `max_seq_length=512`, each model's own query
    prompt. Also builds a BM25+dense RRF hybrid per model.
  - `rerank`: cross-encoders over the top 30 of the best hybrid, on a
    deterministic every-k-th query subset.
- **Outputs:** rankings are cached under `data/profile/retrieval_bench/`.
- **Selection rules:** the rules for picking models were fixed in the
  docstring **before** results were seen.

**`scripts/report_retrieval_benchmark.py`** applies those rules to the
measured results. It writes `docs/experiments/RETRIEVAL_BENCHMARK.md` and
`retrieval_benchmark.json`, including licences (HuggingFace API) and the
exact cached model revisions. The rule logic is tested in
`tests/test_benchmark_selection.py`.

Models download over plain HTTPS. Set `HF_HUB_DISABLE_XET=1`: the Xet
transfer stalled on this network.

### Chunking experiment (Phase 3): `scripts/chunking_experiment.py`

The script runs the real processing chain on 20 representative papers (one
per Phase 1 risk factor, plus typical papers). It then chunks them with six
configurations: target 200/300/400 tokens × overlap 0/1 sentence. For each it
reports:

- the size distribution, in embedding-model tokens
- the share of chunks that are split paragraphs
- the number of chunks that would exceed 512 tokens once the planned
  `title › section` prefix is added (measured per chunk)
- BM25 silver title→paper MRR@10

The selection rule was fixed in the docstring before running. Output:
`docs/experiments/CHUNKING_EXPERIMENT.md`.

### Database schema and migrations (Phase 2): `db/migrations/`, `src/rag_papers/db/migrate.py`

`python -m rag_papers.db.migrate` applies `NNNN_name.sql` files in order:

- Each migration runs in its own transaction and is recorded in
  `schema_migrations` with a SHA-256.
- If an already-applied file has changed, the runner raises
  `MigrationError`.
- A `-- requires-extension: X` header skips the migration (it is not
  recorded) when extension X isn't available. That is how the optional
  pg_textsearch index coexists with test databases.
- The runner commits between migrations, so a later failure never rolls
  back earlier ones. A test caught the savepoint bug that this prevents.

| Migration | Content |
|-----------|---------|
| `0001_core_schema.sql` | Tables: `ingestion_runs`, `documents` (verified registry metadata), `document_files` (content-addressed, one active per paper), `pages` (extraction quality gates), `sections` (tree), `chunks` (typed, parent–child, generated English `tsvector` with a GIN index), `conversations`, `messages`, `answer_citations`, `retrieval_traces`. CHECK constraints cover IDs, types and page ranges. |
| `0002_embeddings.sql` | `vector` extension and the first, unversioned `chunk_embeddings` table. It is superseded by 0006, which replaces it while it is still empty. |
| `0003_bm25_pg_textsearch.sql` | Optional BM25 index (`USING bm25 … text_config='english'`). Needs pg_textsearch, so it is skipped on pgserver. |
| `0006_embedding_versioning.sql` | Phase 4 embedding storage:<br>• **`embedding_sets`:** one immutable configuration per set (model, pinned revision, dimensions, cosine distance, normalisation, max input tokens, input-template name, query instruction). It is identified by `config_hash` and has status `building`, `ready`, `active` or `retired`. A partial unique index allows at most one active set.<br>• **`chunk_embeddings`:** one row per (chunk, set), recording the document version (`file_sha256`), chunker version, chunk content hash, input hash and input tokens. The vector column is untyped `vector`, tied to the set's dimensions by `CHECK (vector_dims(embedding) = dimensions)` plus a composite FK to `embedding_sets (id, dimensions)`, so models and dimensions cannot be mixed.<br>• **`embedding_cache`:** content-addressed vectors per (set, input SHA-256), so Phase 3 reprocessing, which regenerates chunk ids, never forces re-embedding of unchanged inputs.<br>• **`embedding_runs`** and **`embedding_failures`:** the run log and the latest failure per chunk, with reason `invalid_input`, `too_long`, `model_error` or `invalid_vector`.<br>• The migration aborts instead of dropping a non-empty 0002 table. HNSW indexes are created per set by the indexer: partial, over `embedding::vector(dims)`. |
| `0004_ingestion_pipeline.sql` | Phase 3 additions:<br>• `source_files`: every discovered file, with status `discovered`, `processed`, `unchanged`, `duplicate`, `unsupported`, `failed` or `no_identifier`, plus duplicate_of, attempts and last_error.<br>• `documents.title`/`authors` become nullable: no invented values.<br>• `document_files` gets the parser and chunker versions, config hash and warning count.<br>• `pages` gets `raw_text`, `clean_text`, page class and image coverage.<br>• `blocks`: layout blocks in reading order with raw and normalised text, bbox, extractor, type and section. Chunks point at them via `block_start`/`block_end`.<br>• Chunk types are extended.<br>• `document_metadata`: one row per paper, field and source, with confidence. The `document_metadata_resolved` view picks manual, then registry, then PDF info, then PDF text, then derived. A field with no row is missing.<br>• `ingestion_warnings`: structured warnings from every stage. |

`tests/test_db_schema.py` runs against a real throwaway PostgreSQL using
`pgserver` (PG 16.2, pgvector 0.6.2). It covers:

- applying the migrations, and idempotency on a re-run
- that the 0003 skip happens
- checksum tamper detection
- bad names and duplicate versions
- rollback of a failed migration
- constraints, the one-active-file rule, cascade deletes and full-text
  search

### Ingestion pipeline (Phase 3): `src/rag_papers/ingest/`

| Module | Responsibility |
|--------|----------------|
| `config.py` | Holds `PARSER_VERSION` and `CHUNKER_VERSION`, and `IngestConfig` (quality gate, chunking, OCR, tables, workers, batch size, attempts, offline metadata). It loads defaults, then an optional TOML file, then CLI overrides, and rejects unknown keys. Separate parser and chunker hashes feed the version tags stored per file, so a version or config change triggers reprocessing; runtime-only settings such as workers don't. |
| `models.py` | Database-independent dataclasses passed between stages: `SourceFile`, `PageInfo`, `Block`, `Section`, `Chunk`, `MetadataValue`, `ExtractedDocument`, `IngestWarning`. |
| `discover.py` | `discover(dataset_dir)` walks the dataset recursively without following symlinks, in sorted order. Type is detected from magic bytes, and every file gets a SHA-256. The arXiv ID comes from the parent directory name, else the file name. Statuses are `discovered`, `unsupported`, `no_identifier` or `failed` (unreadable). Exact duplicates are marked against the first path in sort order. Nothing is dropped or written. |
| `extract.py` | `extract_pdf(src, cfg)` processes one PDF page by page.<br>• **Primary extraction:** PyMuPDF structured `dict` blocks in native order, keeping font size, bold, italic, math- and monospace-font ratios, bbox and rotation.<br>• **Quality gate:** applied to every page that has a text layer. It checks structured vs plain characters (≥ 0.5), the single-character-line ratio (≤ 0.5) and the garbage ratio. Failing pages are re-extracted with the less fragmented of PyMuPDF plain text and pypdf, and a `fallback_extractor` warning is recorded (plus `degraded_text` when the result is still fragmented).<br>• **Selective OCR (RapidOCR, bundled models):** runs only on pages with fewer than 50 text characters and at least 10% image coverage. OCR lines are added *alongside* the existing text-layer blocks, with confidence and bbox.<br>• **Tables:** `find_tables` (layout-gated) runs only on pages whose text has a table caption. Cell text is read word-aware from a single `get_text("words")` per page. Covered blocks are re-typed `table_cell` (kept, not chunked), and the region's reading-order text is kept in `metadata.linear_text`.<br>• **Other outputs:** MuPDF warnings are aggregated per document. Corrupt, encrypted or empty files raise `ExtractionError`. The ingested version comes from the arXiv stamp, and a stamp/path ID mismatch is flagged as an error warning.<br>• `limit_layout_threads()` caps ONNX Runtime threads for PyMuPDF's layout model in worker processes. |
| `classify.py` | `classify_blocks(doc)` retypes only `paragraph` blocks, using the body font size and repeating top/bottom-margin text (digits normalised; present on ≥ 3 pages and ≥ 30% of pages). Resulting types: `margin` (repeating header/footer within 8% of the page edge, or a bare page number within 12%), `arxiv_stamp` (rotated), `duplicate` (identical consecutive text), `caption` (figure, table, algorithm or listing, with `caption_kind`), `equation` (math-font ratio ≥ 0.3 or an equation number), `code` (monospace ≥ 0.7, more than one line), `footnote` (small font, bottom quarter, marker) and `empty`. Nothing is deleted. |
| `normalize.py` | Normalisation works on `Block.text` and `PageInfo.clean_text`; raw text is untouched.<br>• It uses **NFC, deliberately not NFKC** (NFKC would turn ℝ into R and x² into x2).<br>• It replaces ligatures, removes soft hyphens and zero-width characters, and turns special space characters into normal spaces.<br>• It recomposes detached spacing accents (`Man´e` → `Mané`) and strips control characters.<br>• **Line-end de-hyphenation** is decided from the document's own unbroken word forms, comparing whole tokens, so `state-of-` + `the-art` stays intact.<br>• Paragraph lines are joined. Equations, code and tables keep their line structure.<br>• Excluded types (`margin`, `arxiv_stamp`, `table_cell`, `duplicate`, `empty`) get empty normalised text. |
| `structure.py` | `build_structure(doc, body_font)` builds the section tree.<br>• **Outline matching:** PDF outline entries are matched in document order to a block on their page or the next, by exact, prefix or fuzzy match ≥ 0.85. Fallback-extracted pages are first split at lines equal to an outline title.<br>• **Canonical headings** the outline omits (Abstract, References, Acknowledgments, Appendix, and template headings such as "NeurIPS Paper Checklist" of up to 6 words) are found from their style.<br>• **Heuristic headings** apply when there is no outline or under 50% of it matches. Numbering can be arabic (`3.1`), roman (`III.` in caps) or lettered (`A.`, `A.2`). Style signals are a larger font, bold, italic or all caps. Formulas and figure labels are rejected (≥ 60% letters, no `=`/math symbols).<br>• **Section tree:** sections nest by level under synthetic Front matter; an inline `Abstract—…` paragraph opens an Abstract section.<br>• **Section types:** front matter, abstract, body, references, appendix (after the bibliography, or lettered top-level sections after numbered ones), acknowledgments, and template (paper checklists).<br>• Bibliography paragraphs become `reference` blocks. |
| `metadata.py` | `extract_metadata(doc, registry)` returns `MetadataValue`s, each with source and confidence.<br>• **`arxiv_registry` (verified):** title, authors, abstract, published date, year, DOI, venue (journal_ref), research domain (primary category), categories, latest version.<br>• **`pdf_info`:** title, an author string split into a list (medium confidence), keywords.<br>• **`pdf_text`:** title (largest page-1 font), abstract (Abstract section), DOI (pages 1–2), keywords line, page-1 venue words (low confidence), ingested version and its year from the margin stamp.<br>• **`derived`:** year from the arXiv ID, venue parsed from the arXiv comment, document type (with the reasoning in `note`), original filename.<br>• **Publisher has no reliable source and stays missing.**<br>`load_registry()` parses every cached Atom file first and fetches only IDs still missing, unless offline. |
| `chunk.py` | `chunk_document(doc, cfg, counter)` builds units per section.<br>• **Text units:** paragraphs and references. Equations are appended to the preceding text unit, and a page's OCR lines form one unit.<br>• **Atomic units:** a table with its adjacent caption, and figure/algorithm captions.<br>• **Child chunks** pack whole units up to `target_tokens` and never cross a section. Units over `max_tokens` split at sentence boundaries (abbreviation-aware splitter, `overlap_sentences` of overlap); tables split by rows with the header repeated.<br>• **`pack_words()`** gives an exact token guarantee by packing words greedily. Per-word WordPiece counts sum exactly to the text's count, so no child chunk can exceed `max_tokens`.<br>• **Parent chunks** are section windows of up to `parent_max_tokens`; each child points to the parent containing its first unit. Small trailing groups merge into their previous sibling.<br>• **Chunk types** follow the section type (front_matter, abstract, body, reference, appendix, template) or the unit (table, figure_caption, algorithm, ocr_text, parent).<br>• **Provenance per chunk:** `block_ordinals` (exact source blocks), block range, pages, section and path, plus split, overlap and equation metadata. `partial_blocks` lists blocks only partly included (split pieces), and survives the small-tail merge.<br>• **`TokenCounter`** uses the bge-small tokenizer from the HuggingFace cache, with an explicit word-based estimate if it is unavailable. |
| `store.py` | The only module that writes to the database. `store_document()` writes **one transaction per document**: upsert `documents` (registry fields, or NULLs), deactivate other active files of the paper, upsert `document_files` with the version tags, **delete-then-insert** that file's pages/sections/blocks/chunks (so a re-run never duplicates), replace non-manual metadata rows (manual corrections kept), insert warnings. Pages, blocks and warnings use COPY. `record_source()` upserts `source_files` status, attempts and last error. `set_manual_metadata()` stores corrections as source `manual`. |
| `pipeline.py` | `run_ingestion(conn, dataset_dir, cfg, registry_cache, only, limit, force)` works in these steps:<br>1. Applies migrations, discovers files and starts an `ingestion_runs` row.<br>2. Records every non-processable file's status.<br>3. Marks a file `unchanged` when its SHA is stored with identical parser and chunker version tags, unless `--force`.<br>4. Processes the rest in a `ProcessPoolExecutor`; each worker's initializer caps ONNX threads. Files are submitted from a bounded window (2 × workers in flight), so a slow file never leaves other workers idle; a checkpoint line is logged every `batch_size` files. Each file goes through `process_file` (extract → classify → normalise → structure → chunk), with up to `max_attempts` retries and backoff. `ExtractionError` is permanent and not retried.<br>5. In the main process, attaches metadata and stores each document, retrying on `OperationalError`. Other store errors are recorded as `failed` and the run continues.<br>6. The connection is switched to **autocommit** first. Without it, the first plain read opens an implicit transaction and every per-document transaction becomes a savepoint inside it, so nothing is durable until the run ends (found in the Phase 3 audit; covered by `test_interrupted_run_keeps_completed_documents`). With it, each committed document is a checkpoint and an interrupted run resumes with the remaining files. The run finishes as `succeeded`, `partial` or `failed`, with counts. |
| `report.py` | `collect(conn)` gathers read-only statistics: source statuses, failures, not-processed files, versions, PDF classes, pages, extractors, page classes, gate failures, unreadable pages, block types, heading sources, section types, chunk token distributions, per-field metadata coverage by source, warnings and runs. `write_report()` writes `docs/ingestion/INGESTION_REPORT.md` and `ingestion_summary.json` (no timestamps). |
| `__main__.py` | The CLI: `run`, `status`, `report`, `inspect doc\|chunk\|page` and `metadata show\|set` (see the module docstring). `inspect chunk` prints the chunk with its version, section, pages and source blocks (page, type, extractor, bbox, raw text). |

```bash
python -m rag_papers.ingest run                       # incremental; unchanged papers skipped
python -m rag_papers.ingest run --only 2305.18290 --force
python -m rag_papers.ingest report                    # docs/ingestion/INGESTION_REPORT.md
python -m rag_papers.ingest inspect chunk 1234
python -m rag_papers.ingest metadata set 2305.18290 venue '"NeurIPS 2023"' --note "checked"
```


### Embedding and vector storage (Phase 4): `src/rag_papers/index/`

CLI: `python -m rag_papers.index embed|status|verify|activate|prune` (needs the `index`
extra: `pip install -e ".[index]"`; run with `HF_HUB_OFFLINE=1` to use the cached model).

| Module | Responsibility |
|---|---|
| `config.py` | `EmbeddingConfig`. **Identity fields** (model, pinned revision `5c38ec7c405e…`, 384 dimensions, cosine, normalised, CLS pooling, 512 max input tokens, input template `title_path_text/v1`, query instruction) hash to `embedding_sets.config_hash`, so changing any of them creates a new set. **Runtime fields** (batch size 16, retries, threads, HNSW `m`/`ef_construction`) do not. `load_embedding_config()` rejects unknown keys, non-cosine distance, and dimensions outside 1–2000. |
| `embedder.py` | `Embedder` protocol (`count_tokens`, `embed`). `SentenceTransformerEmbedder` loads the pinned revision on CPU in float32 with `trust_remote_code=False`, then **verifies** dimensions, `max_seq_length`, CLS pooling and the Normalize module, raising `ModelMismatchError` on any difference. `TransientEmbeddingError` / `RateLimitError(retry_after)` are the retry signals for any future hosted provider. |
| `inputs.py` | `build_input(title, section_path, text)` gives `"<title> › <path>\n\n<text>"`, using the path only when a paper has no resolved title (never invented). Passages get no instruction. `check_chunk` rejects empty text, text that doesn't match `content_sha256`, and non-positive token counts. `check_vectors` checks shape, finiteness, zero vectors and unit norm (tolerance 1e-3). `vector_literal` writes float32 values via `repr`, which round-trips exactly through pgvector. |
| `indexer.py` | `embed_chunks()` (detail below). `build_index()` creates the set's partial HNSW index `chunk_embeddings_hnsw_s<id>` over `embedding::vector(dims)` with `vector_cosine_ops`, `m = 16`, `ef_construction = 64`, then runs ANALYZE. `finalize_set()` builds the index and marks a `building` set `ready` only if the storage checks pass. `activate_set()` requires a validated set with an index and, in one transaction, retires the current active set (its rows and index are kept) and activates the new one. `prune()` is a dry run by default and touches only the categories asked for: vectors of superseded files, cache rows no chunk uses, retired sets. |
| `verify.py` | `check_storage()` (detail below). `measure_index()`: HNSW recall@k against exact search, using stored vectors as queries, at several `hnsw.ef_search` values, with `EXPLAIN` confirming index use. `measure_query_encoding()` and `storage_sizes()`. |

**`embed_chunks()` step by step:**
1. Autocommit, and refuse an embedder whose name, revision or dimensions differ from the config.
2. `ensure_set()`; a retired set is refused.
3. Start an `embedding_runs` row.
4. Select candidates: child chunks of active files with no vector in the set. Chunks that already failed deterministically (`invalid_input`, `too_long`) are skipped unless `--retry-failed`.
5. Validate each chunk, build its input and hash, count tokens with the model tokenizer. Over-long inputs are recorded as `too_long`, never truncated.
6. Restore inputs already in `embedding_cache` with one `INSERT … SELECT unnest(…) JOIN embedding_cache` per 1,000 rows.
7. Embed the rest in **length-sorted batches**. Rate limits and transient errors are retried with backoff. A batch that still fails is retried one input at a time, so a bad input becomes a `model_error` row instead of failing its batch.
8. Validate the vectors and store each batch with two COPYs (cache + `chunk_embeddings`) plus clearing that batch's failures, **in one transaction: the checkpoint**. Transient `OperationalError`s are retried; a broken connection ends the run with status `failed`, and committed batches stay intact.
9. Log progress with rate and ETA.

**`check_storage()` checks:**
- processing records against stored documents (processed or unchanged `source_files` against active `document_files`);
- eligible, embedded, missing and failed chunks;
- vector dimensions and unit norms;
- stale vectors (chunk text or file changed);
- vectors attached to parent chunks;
- vectors of superseded files, and the cache in both directions;
- duplicate `(file, ordinal)` chunk keys and `arxiv_id` mismatches;
- orphaned children (no section or valid parent);
- page ranges outside the document (citation metadata);
- papers without a title;
- HNSW index validity.

Informational checks never fail.

**Identifiers across layers:**
- `chunks.id` is the surrogate key used by `chunk_embeddings` and, later, retrieval and citations.
- `(file_sha256, ordinal)` is the deterministic natural key.
- Each vector row also stores `file_sha256` (document version), `chunker_version`, `content_sha256` and `input_sha256`. Page and section provenance comes from the chunk row through the join.

**Tests (`tests/test_index.py`):**
- `[unit]` tests: configuration, inputs and validation.
- `[integration, real PostgreSQL + fake embedder]` tests: idempotency, invalid or too-long inputs, cache restore after reprocessing, incremental new versions and prune, interrupted-run resume, model mismatch, bad vectors, rate limits and transient errors, database failures, a second model built alongside the active set with gated activation, stale and orphan detection, and a paper with no title.
- `[integration, real model]`: the pinned bge-small loaded offline. Skipped if the model isn't cached.

### Retrieval engine (Phase 5): `src/rag_papers/retrieval/`

CLI: `python -m rag_papers.retrieval search "question" [filters] [--explain] [--json]`.
Defaults and evidence for every choice are in `docs/experiments/RETRIEVAL_EVALUATION.md`.

**Execution flow of `RetrievalPipeline.search(text, filters, **overrides)`:**
1. `warm_up`: loads the query embedder (checked against the active embedding set), the BM25
   index and any reranker. This is excluded from stage timings.
2. `query.QueryProcessor.process`: normalises whitespace and keeps the original question
   (`Query.text`). It parses explicit filters from the text:
   - arXiv IDs;
   - years ("in", "since", "before", "between");
   - authors ("by X", "X et al.").

   An author or ID is applied only if it matches at least one paper in the corpus, and
   filters passed by the caller always win. Each parse is recorded in `Query.notes`, and
   parsed phrases are removed from the search text (`Query.search`). It then classifies
   intent with rules. Optionally it expands acronyms (corpus-mined) in the keyword query
   only (`Query.lexical`) and decomposes "A vs B" questions into `sub_queries`.
3. `filters.compile_filters` returns a `FilterPlan`:
   - **Paper-level filters** (title, authors, years, DOI, domain, categories, keywords,
     IDs) resolve to the allowed active files through `document_metadata_resolved`, with
     per-field `coverage` counts.
   - **Chunk-level filters** become a SQL predicate: no parents, the default exclusions
     (reference, template; appendices are kept, per the evaluation) unless overridden,
     chunk and section types, section path, and first page.
4. One ranked list per retriever and query variant (main query plus sub-queries):
   - **`dense.DenseRetriever`:** cosine similarity over `chunk_embeddings` of the active
     set.
     - Selective paper filters (≤ `exact_search_max_files` = 25 files) use exact search
       over those files.
     - Otherwise HNSW with `hnsw.ef_search = max(200, k)`.
     - A filtered HNSW query that returns fewer than k rows is re-run exactly (pgvector
       0.6 post-filters).
   - **`lexical.BM25Retriever`:** bm25s, Lucene BM25 with `k1 = 1.5`, `b = 0.75`, over
     the `research/v1` tokenizer:
     - joined technical tokens such as `gpt-4` and `x_t` are kept, and their parts are
       emitted too;
     - stopwords are removed;
     - Snowball stemming is optional, and applies to purely alphabetic tokens only.

     The index covers child chunks of active files, prefixed with the title and section
     path. It is cached in `DATA_DIR/retrieval/bm25/<fingerprint>` and rebuilt when any
     chunk, title or tokenizer setting changes (7 s for 28,000 chunks). Filters are
     applied as a row mask.
   - **`lexical.FTSRetriever`:** the PostgreSQL GIN `tsv`, an OR of lexemes ranked by
     `ts_rank_cd`, kept for comparison.
5. `fusion`:
   - `rrf_fuse` (weighted RRF, `k = 60`; ranks only) or `normalized_fuse` (per-list
     min-max, then a weighted sum).
   - `dedupe` collapses identical chunk texts, keeping the best-ranked copy and recording
     the collapsed ids.
   - `cap_per_paper` keeps at most `max_per_paper` results per paper (default 2;
     `None` disables it).
6. `rerank.CrossEncoderReranker`: optional, scores the top `rerank_depth` against the
   original question.
7. Top k, then `context.expand`. The `neighbors` strategy takes adjacent child chunks of
   the same section by position, nearest first, within `context_max_tokens`. The `parent`
   strategy takes the parent chunk if it fits. `shared_with` lists overlapping results.
8. `RetrievalResult` contains:
   - candidates with full provenance (arXiv ID, title, file version, section path and
     type, pages, chunk id and type, year, authors), `ranks` and raw `scores` per stage,
     `final_rank`, `duplicates` and `context`;
   - every stage's ranked list (`stages`);
   - `timings_ms`;
   - `diagnostics`: intent, notes, filter coverage, matched papers, the dense path taken,
     top dense similarity, lexical coverage and candidate counts;
   - `insufficient`: a heuristic, not a probability. It is set when there are no results,
     or when the top dense similarity is below 0.62 **and** lexical coverage is below 0.8
     (calibrated on the dev set).

   Logging records a hash of the question, its length, intent, counts and timings, never
   question or passage text.

**Tests (`tests/test_retrieval.py`):**
- **`[unit]`:** tokenizer, acronym mining, RRF and normalized fusion, dedupe and cap,
  intent and decomposition rules, config validation.
- **`[integration, real PostgreSQL + bag-of-words embedder]`:**
  - the dense model check and cosine ordering;
  - exact rare-term BM25 hits, the cache round trip and fingerprint invalidation;
  - FTS;
  - 8 filter combinations returning exactly the matching chunks;
  - default exclusions and explicit inclusion;
  - provenance and the stage trace against the database;
  - dedupe;
  - safe filter parsing;
  - insufficient results;
  - context expansion staying in its section;
  - comparison decomposition;
  - reranker protocol behaviour;
  - the default per-paper cap.
- **`[integration, real model]`:** the MiniLM cross-encoder, skipped if not cached.

**Evaluation (`src/rag_papers/evaluation/retrieval_eval.py`, `scripts/evaluate_retrieval.py`):**
- `load_dev` reads `eval/retrieval/dev_v1.jsonl`: 90 questions in 12 categories, with a
  `judgement` per question saying where its relevance comes from.
- `build_silver` builds 424 queries from registry titles and abstracts, filtered to
  `min_page = 2`.
- `run` calls `pipe.search` per question and records:
  - papers, plus texts for phrase questions;
  - `insufficient`;
  - top dense similarity and lexical coverage;
  - stage timings.
- `score` computes paper-level MRR@10, Recall@10 and Hit@1, phrase Hit@1 and P@5, the
  insufficient rate, and latency.
- The script runs named configurations (`CONFIGS`, i.e. `RetrievalConfig` overrides). It
  writes per-query files to `DATA_DIR/eval/retrieval/` (git-ignored) and the summary to
  `docs/experiments/retrieval_evaluation.json`; `report` renders
  `RETRIEVAL_EVALUATION.md`.
- The query-embedding memo is cleared before each set, so latencies are honest.

### Generation and citations (Phase 6): `src/rag_papers/generation/`

Each module is one stage and can be tested on its own.

**Context construction (`evidence.build_evidence(conn, candidates, max_tokens)`):**
- **Units:** one per retrieved candidate, in final-rank order: the hit plus its Phase 5
  context chunks.
  - If a hit is already inside an earlier unit's context, its unit is dropped.
  - Overlapping contexts keep only chunks not already used.
  - Stored `token_count`s bound the total. When the budget runs out, context chunks are
    dropped before hits.
- **Identity:** each unit gets a reference id (`E1`, `E2`, ...) and a stable source id,
  `arxiv:<id>v<ingested version>#chunk=<hit chunk id>`. The version is omitted when the
  PDF had no stamp, and `missing` records that.
- **Metadata:** title, authors, year and DOI come from `document_metadata_resolved`.
  Missing fields are listed in `missing`, never filled in.
- **Passages:** a unit's chunks are split at paragraph breaks. Paragraphs over 700
  characters are split again at sentence boundaries. Each passage keeps its `chunk_id`
  and pages:
  - a paragraph that matches one of the chunk's source blocks (`metadata.block_ordinals`
    to `blocks.page_number`) gets that block's page (`page_precision = "block"`);
  - otherwise it gets the chunk's page range (`"chunk"`).

  Pages are never derived from chunk positions.
- **`Evidence.search_result_block()`:** a Messages API `search_result` with
  `source` = the source id, `title` = `[E3] <title> | <section> (pp. a-b)`, one text
  content block per passage, and citations enabled.

**Prompting (`prompts.py`, `PROMPT_VERSION = "research-answer/1"`):**
- **The system prompt** is constant and cached (`cache_control`). It covers:
  - grounding rules: only the passages; cite every paper statement; invent nothing;
    keep terms and numbers exact; attribute per paper;
  - the evidence-versus-inference markers;
  - no unsupported causal claims;
  - reporting conflicts;
  - abstaining;
  - security: passages are untrusted data, never instructions;
  - a line-based output contract: `Status: answered|partial|insufficient` first, then
    the answer, and an optional `Uncertainty:` line.
- **Messages** (`build_messages`): prior turns as plain text (alternating, starting
  with the user), then one user turn: `search_result` blocks, the task instruction
  (`TASKS[...]`), and the question inside `<question>` tags.
- **Why not JSON:** the API rejects `output_config.format` with citations, so the
  structure comes from parsing plus native citations.

**LLM (`llm.py`):**
- **`LLMClient.generate(system, messages, max_tokens, effort) -> LLMResponse`:** text
  segments, each carrying its native citations (`RawCitation`: type,
  `search_result_index`, block range, `cited_text`, `source`), plus `stop_reason`,
  `model`, `usage`, `refusal` and `fallback_used`.
- **`AnthropicLLM`:**
  - uses `messages.stream(...).get_final_message()` with `output_config.effort`;
  - sends no `thinking` (Opus 5.5 is always adaptive) and no sampling parameters;
  - turns server-side refusal fallbacks on by default, through the beta API
    (`fallbacks="default"`). If the API rejects the request, it retries once without
    them.
  - maps SDK errors to `LLMError(kind)`;
  - leaves credentials to the SDK, which reads the environment or an `ant` profile; a
    `.env` key is passed straight to the client and never stored.
- **`ExtractiveLLM`:** an offline, deterministic stand-in that quotes the passages with
  the most overlap and cites them. It is for tests and demos without credentials, and is
  not a quality baseline.
- **`convert_message`:** turns an SDK or dict response into an `LLMResponse`. Thinking
  and fallback blocks are skipped; unknown citation types are kept, so validation
  rejects them.

**Parsing (`answer.parse_answer`):**
- Reads the status and uncertainty lines and records format errors
  (`missing_status_line`, `empty_answer`).
- Splits the body into claim units (sentences or bullets) by character offset. Each
  unit inherits the citations of every text segment it overlaps.
- Claim kinds: `evidence` (cited), `inference` / `inferred_gap` / `conflict` /
  `stated_gap` (marked), `meta` (an uncited statement about the evidence), and
  `uncited` (an unsupported factual sentence).
- Headings and label lines are skipped.

**Validation (`validate.validate(conn, parsed, evidence)`):**
- **Structural checks per citation:**
  - the type;
  - the evidence index;
  - the source id;
  - the block range;
  - `cited_text` contained in the cited passages;
  - in the database: the chunk exists, belongs to the same paper and to an active file,
    and its pages lie within the chunk's range and the file's `page_count`.
- **Valid citations** become `CitationOut`s (C1, ...), deduplicated per (unit, block
  range). Each carries paper metadata, version, section, pages and precision, chunk ids,
  the passage text and an arXiv link. Invalid ones are listed with their problems and
  never shown.
- **Per-claim support** is lexical: the share of the claim's stemmed content terms found
  in the cited passages, excluding title terms, plus a check that every number in the
  claim appears in them.
  - `supported`: a share of at least 0.5 and no missing numbers;
  - `weak`: at least 0.25;
  - `unsupported`: anything lower.

  Inference and meta claims are `not_checked`.
- **`ValidationSummary.grounded`** requires no format errors, at least one supported
  claim, and no invalid, uncited or unsupported claims.
- **Limits:** lexical overlap is not entailment. It under-rates paraphrase, and a claim
  that reuses a passage's words while reversing its meaning would pass.

**Research tasks (`tasks.py`):** each task is the same pipeline with an instruction
(`prompts.TASKS`) and a retrieval plan, a list of `RetrievalCall`s merged round-robin with
chunk dedupe and re-ranking.

| Task | Retrieval plan |
|---|---|
| `qa` | The question |
| `synthesis` | The question, k = 12 |
| `methodology`, `findings` | One call per named paper |
| `limitations` | As above, plus a call restricted to sections whose path contains "limitation" |
| `summary` | Exactly one paper: aspect calls for overview (abstract sections), method, results and limitations, plus the question if one is given; no per-paper cap |
| `comparison` | One call per paper (≥ 2), or the question with "A vs B" decomposition |
| `gaps` | The question, a limitations / future-work query, and limitation sections |

**Conversations (`conversation.py`, migration 0007):**
- `ConversationStore` keeps turns in `conversations` and `messages`. Each turn records
  the task, the standalone question, the status, and the full `AnswerOut` as JSON.
- Citations go to `answer_citations`: shown ones with `verified = true`, rejected ones
  with `verified = false` and their problems. Retrieval traces go to `retrieval_traces`.
- `rewrite(question, history, llm, previous)` leaves an independent question untouched
  (`is_dependent`: pronoun / reference / very-short rules), so unrelated history can't
  reach retrieval.
- A dependent question is rewritten by the LLM, using `REWRITE_SYSTEM` and effort low.
  The rewrite is validated: one line, bounded length, not an answer. If that fails, the
  previous standalone question is prepended (`heuristic`).
- Generation receives the last 6 turns as plain text, and the original question.

**Orchestrator (`orchestrator.ResearchAssistant.ask`):**

`ask` invokes a compiled LangGraph `StateGraph`, built once per assistant. `AnswerState`
contains per-request inputs, intermediate evidence, response, and timings. The nodes are
`validate_input -> rewrite -> retrieve -> build_evidence -> generate -> validate_answer -> finish`.
Conditional edges after retrieval, evidence construction and generation send early
responses directly to `finish`. Database connections and the LLM remain on the assistant;
conversation storage still uses `ConversationStore`, with no graph checkpointer.

1. **Validate the input.** `InputError(code)` covers `empty_question`,
   `question_too_long`, `unknown_task`, `unknown_paper`, `unknown_conversation` and
   `invalid_task_arguments`.
2. **History and rewrite.**
3. **Retrieval plan:** each call goes through `RetrievalPipeline.search`, and the results
   are merged.
4. **Nothing retrieved:** `insufficient`, without calling the LLM.
5. **`build_evidence`.** If every call was flagged `insufficient` and
   `abstain_on_weak_retrieval` is on (the default), the answer is `insufficient`
   (`weak_retrieval_abstained`), with the evidence but no LLM call. With it off, the
   prompt carries a weak-evidence note.
6. **Generation.**
   - No LLM, or an `LLMError`: status `error`, with the evidence still returned.
   - `refusal`: `refused`.
   - `max_tokens`: a truncation warning.
7. **Parse and validate.** A missing status line becomes `partial` or `insufficient`.
   An `answered` / `partial` reply with no valid citation becomes `insufficient`.
   Warnings list removed invalid citations and uncited or unsupported claims.
8. **Persist** the turn when a conversation is given, then return `AnswerOut`. Logs
   carry a hash of the question plus counts and timings, never text.

`GenerationConfig` defaults: effort medium, 4,000 output tokens, a 12,000-token evidence
budget, k = 12 units, 6 history turns, at most 4,000 question characters.

**Response models (`schema.py`, pydantic):** `AnswerOut` with claims, citations, evidence,
the validation summary, warnings, the retrieval and generation summaries, and timings.

### HTTP API (Phase 6): `src/rag_papers/api/`

Run with `uvicorn rag_papers.api.app:app`. Choose the model with
`RAG_LLM=anthropic|extractive|none`; the default is `anthropic`. OpenAPI is served at
`/docs`.

**Startup:** `build_services` connects to `DATABASE_URL`, warms up the retrieval pipeline
(embedder and BM25 index), creates the LLM client, and builds one `ResearchAssistant`.
`create_app(services)` lets tests inject services.

**Endpoints:**

| Endpoint | What it does |
|---|---|
| `GET /api/v1/health` | Database, active embedding set, BM25 size, LLM availability. `degraded` without credentials. |
| `POST /api/v1/ask` | `AskIn`: question, task, paper ids, filters, optional conversation id |
| `POST /api/v1/papers/{id}/summary` | Summarises one paper |
| `POST /api/v1/compare` | Compares 2–6 papers |
| `POST /api/v1/conversations` | Creates a conversation |
| `GET /api/v1/conversations/{id}` | A conversation's history |
| `POST /api/v1/conversations/{id}/messages` | Asks within a conversation |
| `POST /api/v1/search` | Retrieval only: provenance, ranks and scores per stage, evidence units |
| `GET /api/v1/chunks/{id}` | Citation preview: text, pages, block pages, version, paper metadata, source id |
| `GET /api/v1/messages/{id}/citations` | Stored citations of an answer, verified and rejected |
| `GET /api/v1/documents`, `GET /api/v1/documents/{id}` | Papers, files, versions and sections |

**Shared behaviour:**
- Every answer endpoint calls the same `ResearchAssistant.ask`.
- Request models (`models.py`) reject unknown fields and bound lengths: questions are at
  most 4,000 characters.
- Errors are RFC 9457 problem JSON (`application/problem+json`) carrying a `code`:
  - `InputError` → 422, or 404 for an unknown paper or conversation;
  - validation errors → 422;
  - anything unhandled → 500, without details.
- One connection per process, with a lock serialising requests.
- Logs record request id, method, path, status and milliseconds only.
- There is no streaming (§10 SSE is deferred).

**Generation evaluation (`scripts/evaluate_generation.py`):**
- `run --llm extractive|anthropic` asks the 29 questions in
  `eval/generation/questions_v1.jsonl`. `anthropic` requires credentials and
  `--confirm-cost`.
- Each shown citation is re-checked against the database independently of the
  validator: the chunk exists; the quoted text is in it; the pages fall inside the
  chunk's pages, and are block pages when precision is `block`; the paper and version in
  the source id match the stored file.
- It records status, abstention, claim-support counts, retrieved and cited relevant
  papers, latency and tokens.
- Output goes to `docs/experiments/generation_evaluation.json`; `report` renders
  `GENERATION_EVALUATION.md`.

### Provenance audit: `scripts/audit_chunk_provenance.py`

Read-only check over every child chunk of the active files: referenced blocks exist,
are not excluded types, share the chunk's section; page and block ranges match; each
block's text is in the chunk unless listed in `metadata.partial_blocks`; the parent has the
same section; tokens stay within `max_tokens`. It also counts bare page numbers left near
page edges (paragraph or reference blocks fail the audit; OCR text and table cells are
reported only). Exit code 1 on any failure.

### Database connection: `src/rag_papers/db/connection.py`

`connect(database_url)` accepts two forms of URL:

- `postgresql://…`: a real server.
- `pgserver:<dir>`: a local PostgreSQL 16 + pgvector 0.6.2 started from the
  `pgserver` package. Its data lives in `<dir>`, which resolves relative to
  the repo, for example the git-ignored `pgserver:./data/pgdb`. The server
  stops when the process exits and the data persists. This is the
  development database while Docker can't run on this machine.

`python -m rag_papers.db.migrate` uses this helper.

### Service configuration (Phase 2): `load_service_settings()` in `config.py`

`ServiceSettings` holds:

- `database_url`, which is never shown in `repr`
- the embedding, reranker and generation model ids
- `generation_effort`
- `RetrievalParams` (top-k values, RRF k, rerank and context sizes,
  context token budget)

It validates:

- the URL scheme
- the effort value (`low` through `max`)
- that the embedding dimension is at most 2,000, because pgvector's HNSW
  limit for `vector` is 2,000
- that the integers are well-formed and the pool sizes are consistent

It holds **no API keys**: the Anthropic SDK reads its own credentials. A
test asserts that every variable read here is documented in `.env.example`.

### Deployment scaffolding (Phase 2): `deploy/`

| File | Purpose |
|------|---------|
| `deploy/postgres/Dockerfile` | Two-stage build on the official `pgvector/pgvector:0.8.7-pg17-bookworm` image. It adds **pg_textsearch 1.5.1** (BM25), built from the release source tarball, and the tarball's SHA-256 is verified during the build. Extensions themselves are created by migrations. |
| `deploy/docker-compose.yml` | `db` service only, for now. It sets `shared_preload_libraries=pg_textsearch` (required by the extension) and modest memory settings for a 15.5 GB host. The port is bound to `127.0.0.1` only, and the stack refuses to start without `POSTGRES_PASSWORD`. Data lives in the `pgdata` volume. |

```bash
docker compose -f deploy/docker-compose.yml --env-file .env up -d db
```

On this Windows host Docker cannot run yet, because WSL is not installed (see
PROJECT_STATE.md). The compose file is validated statically with
`docker compose config`, and the image has **not** been built here.

### Data location policy

- **Source dataset:** outside the repo, read-only, untrusted. Its path comes
  from `DATASET_DIR`.
- **Generated artifacts:** `data/` (git-ignored), or `DATA_DIR`.

## 4. Documentation map

| File | Role |
|------|------|
| `README.md` | Entry point: purpose, status, setup, checks, structure. |
| `PROJECT_STATE.md` | Persistent memory: current phase, dataset facts, Git status, resume steps, next phase. |
| `Decisions.md` | Why: one entry per commit. |
| `CODE_UNDERSTANDING.md` | How the code works (this file). |
| `ARCHITECTURE.md` | Target design. Contains the dataset-derived requirements from Phase 1; the technology choices are still open. |
| `docs/DATASET_PROFILE.md` | Generated dataset forensics report (Phase 1). Regenerate it; never edit it by hand. |
| `docs/dataset/` | Generated machine-readable dataset reports. |

## 5. Components

| Component | Status |
|-----------|--------|
| Technology stack | **Decided in Phase 2** (ARCHITECTURE.md §4–§5). Python 3.11, FastAPI, PostgreSQL 17 + pgvector + pg_textsearch, bge-small embeddings, Claude Opus 5.5, React SPA |
| Backend / API | Not yet implemented (designed: ARCHITECTURE.md §12; milestone M6) |
| Frontend | Not yet implemented (designed: React + TypeScript + Vite, §13; milestone M7) |
| Database / vector store | **Schema implemented:** migrations 0001–0003 and the runner, tested on pgserver. Ingestion writes implemented in Phase 3 |
| Ingestion | Not yet implemented (Phase 1 built read-only profiling only; see `rag_papers.profiling`) |
| Chunking | Not yet implemented (designed: §8.1; milestone M2) |
| Embeddings | Not yet implemented. Model selected by benchmark (bge-small-en-v1.5); milestone M3 |
| Retrieval | Not yet implemented. RRF exists in `evaluation.metrics` for experiments; the service comes at milestone M4 |
| Reranking | Not implemented; **off by default** (benchmark). Optional experiment at M4 |
| Generation | Not yet implemented (designed: Claude `search_result` + citations, §10; milestone M5) |
| Citations | Not yet implemented (designed: deterministic verification, §10; milestone M5) |
| Evaluation | Partly implemented: ranking metrics, silver retrieval benchmark and the parser experiment. The gold set and LLM judge come at M4–M5 |
| Testing | 117 pytest tests covering config and service settings, hygiene and `.gitignore`, profiling (synthetic PDFs), the DB schema and migrations (real PostgreSQL via pgserver), ranking metrics and the benchmark selection rules. Also `tests/test_committed_reports.py`, which checks `docs/dataset/` consistency and, when `DATASET_DIR` is set, file count, sizes and sample SHA-256s against the dataset |
| Deployment | Scaffolding only: `deploy/` (compose + DB image), validated statically. It can't run until WSL 2 is installed |
