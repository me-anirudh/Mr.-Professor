# Architecture

> **Status: requirements defined, no design chosen.**
>
> - Phase 1 measured the corpus. Section 2 lists the **dataset-derived
>   requirements** (DR-n). Each is backed by evidence in
>   `docs/DATASET_PROFILE.md`.
> - **No technology has been selected yet.** Parsers, stores, models and
>   frameworks are chosen in Phase 2, recorded in `Decisions.md`, then
>   written up in sections 3–9.
> - Where Phase 1 tested a tool, its measured behaviour is noted as
>   evidence, not as a choice.

## 1. Context and goals

- **Goal:** answer questions over the AI-safety research-paper corpus with
  grounded, verifiable citations.
- **Quality attributes:**
  - answer faithfulness
  - citation accuracy (paper, version, section, page)
  - retrieval recall on technical content (tables, equations, figure
    captions)
  - robustness to adversarial content
  - reproducibility
  - local-first operation
- **Verified corpus facts** (see `docs/DATASET_PROFILE.md` for the full
  numbers):
  - **Composition:**
    - 212 PDFs, one per `<arxiv-id>/paper.pdf`, all valid and readable.
    - 0 exact duplicates and 0 near-duplicate papers.
    - All 212 arXiv IDs resolve in the arXiv registry.
  - **Format:**
    - All born-digital: 211 `digital`, 1 `mixed` (a single image-only
      figure page).
    - 0 scanned documents and 0 OCR text layers.
  - **Size:**
    - 5–231 pages, median 24; 6,343 pages in total.
    - Median about 12k words.
    - Mostly published in 2025–2026.
  - **Structure:**
    - 207/212 have a recognisable academic structure.
    - 156/212 have a PDF outline.
    - About a third use two-column layouts.
  - **Content:**
    - Tables and figures are pervasive.
    - Math-dense papers exist.
    - Prompt and code transcripts appear in monospace.
    - Literal jailbreak and prompt-injection strings appear inside papers.
- **Host constraints:** Windows 11, 22-core CPU, no GPU, 15.5 GB RAM.

## 2. Dataset-derived requirements

These are requirements, not technology decisions.

### Parsing and extraction

- **DR-1. Text-layer extraction is the primary path.**
  - Evidence: the corpus is born-digital; native reading order is correct on
    the sampled two-column papers; structured extraction recovers 99.5% of
    plain-text characters.
  - Requirement: the parser must not reorder two-column pages
    top-to-bottom across columns (PyMuPDF `sort=True` does exactly that and
    must not be used for two-column pages).
- **DR-2. Per-page extraction quality gates with fallback.**
  - Each page is checked for: structured-vs-plain character ratio,
    single-character-line ratio, garbage-glyph ratio and plausible-word
    ratio.
  - A page failing the gate is re-extracted with an independent extractor
    and flagged.
  - Evidence: 2412.04984 loses most text on 45 pages under MuPDF structured
    extraction and is glyph-fragmented under every tested parser.
- **DR-3. Layout-aware extraction where it adds measured value.**
  - Use it for heading hierarchy (56 papers have no PDF outline), tables,
    and figure/caption association. It is not needed for basic text.
  - Its cost must fit the host: Docling (default pipeline, CPU) took
    minutes per table-dense paper in Phase 1.
- **DR-4. No document-level OCR.**
  - Evidence: 0 scanned documents. The few image-only pages carry no body
    text missing from the text layer (inspected).
  - Optional: OCR or multimodal description of figure images only.
- **DR-5. Equations must be preserved, at minimum as linearised text.**
  - Keep equation numbers so references such as "Eq. (2)" resolve.
  - Docling's default pipeline replaces display equations with
    placeholders. That is unacceptable as the only path.
- **DR-6. Tables are first-class units.**
  - Preserve row/column structure as Markdown tables, together with their
    caption and page.
  - Plain extractors emit one cell per line, which loses table structure.

### Normalisation and chunking

- **DR-7. Text normalisation before chunking:**
  - NFKC (ligature code points exist)
  - de-hyphenation of line-end breaks ("mod els" is a top corpus
    "phrase")
  - recomposition of detached diacritics
  - removal of running headers/footers and page numbers
- **DR-8. Structure-aware chunking.**
  - Respect section and subsection boundaries.
  - Never chunk across the bibliography.
  - Keep references and appendices as separate, filterable regions.
  - Tag template boilerplate (e.g. the NeurIPS checklist, found verbatim in
    4 papers) so it can be excluded.
  - Treat tables, captions and algorithm blocks as atomic units.
  - Handle long documents (up to 231 pages).

### Metadata, citations and versions

- **DR-9. Two metadata layers, never mixed.**
  - **Verified:** arXiv registry. Fields: ID, title, authors, dates,
    latest version, categories, DOI/journal_ref where present, comment.
  - **Extracted:** from the PDF. Fields: ingested version from the margin
    stamp, section path, page.
  - Inferred topics must never be presented as metadata.
- **DR-10. Citations carry:** arXiv ID, **ingested version (vN)**, title,
  authors, year, section heading and page number(s).
  - 13 PDFs are older than arXiv's latest version.
  - 7 PDFs have no arXiv stamp.
  - At least 2 papers changed title between versions.
- **DR-11. Filterable metadata:**
  - primary and cross-listed category
  - publication date and year
  - content type (body, table, figure caption, equation, reference,
    appendix, template)
  - quality flags

### Retrieval and generation

- **DR-12. Retrieval must handle:**
  - high topical overlap (topic clusters separate poorly; silhouette
    ≤0.035)
  - dense shared acronyms (RLHF, DPO, SAE, CoT, ASR)
  - exact entity queries for models and benchmarks, which suggests a
    lexical component alongside semantic retrieval
  - math-heavy passages
  - recency, since most papers are from 2025–2026
- **DR-13. Retrieved text is untrusted data.**
  - The corpus contains literal jailbreak and prompt-injection strings as
    research content.
  - Generation must isolate retrieved context from instructions, and
    evaluation must include injection-robustness cases.

### Operations

- **DR-14. Reproducible, idempotent ingestion.**
  - Content hashes (SHA-256 per file) identify documents.
  - Re-running must not duplicate data.
  - New papers must be profiled with the same quality gates.

## 3. System overview

_To be defined in Phase 2._

## 4. Offline pipeline

| Stage | Responsibility | Requirements | Design |
|-------|----------------|--------------|--------|
| Ingestion / parsing | PDF → structured text + metadata | DR-1–6, DR-9, DR-14 | TBD |
| Cleaning / normalisation | Ligatures, hyphenation, headers/footers, math | DR-5, DR-7 | TBD |
| Chunking | Structure-aware segments with provenance | DR-6, DR-8, DR-10 | TBD |
| Embedding | Dense (and possibly sparse) representations | DR-12 | TBD |
| Indexing / storage | Vector, lexical and metadata stores | DR-11, DR-12, DR-14 | TBD |

## 5. Online (query) pipeline

| Stage | Responsibility | Requirements | Design |
|-------|----------------|--------------|--------|
| Query understanding | Rewriting, decomposition, filters | DR-11, DR-12 | TBD |
| Retrieval | Candidate passages | DR-12 | TBD |
| Reranking | Precision on top-k | DR-12 | TBD |
| Generation | Grounded answer synthesis | DR-13 | TBD |
| Citation | Map claims → paper/version/section/page | DR-10 | TBD |

## 6. Interfaces

API, CLI and UI: _to be defined._

## 7. Data model

Document, version, section, chunk, table, figure-caption and citation
schemas: _to be defined (DR-6, DR-8–11)._

## 8. Evaluation architecture

_To be defined._ It must cover:

- retrieval recall/precision
- answer faithfulness
- citation correctness, including the version
- table and equation questions
- prompt-injection robustness (DR-13)

## 9. Security considerations

- Paper text is untrusted (DR-13): never executed or followed as
  instructions.
- Secrets come only from the environment, never from source.
- The source dataset is read-only and lives outside the repository.
  `load_settings()` enforces this.
- External metadata (arXiv API XML) is parsed with `defusedxml` over
  verified TLS.

## 10. Deployment

_To be defined._

## 11. Open questions for Phase 2

- **Primary text extractor:** PyMuPDF and pypdf both gave correct native
  order and kept linearised equations. Choose the primary extractor, the
  fallback extractor, and the licence implications. PyMuPDF is AGPL.
- **Layout and table extraction:** pymupdf4llm (fast, Markdown tables, but
  shares MuPDF's structured-text failure) or Docling (strong tables, but
  slow on CPU and drops equations by default)? Or a hybrid that runs
  layout processing only on pages with tables?
- **Heading hierarchy** for the 56 papers without an outline.
- **Embeddings:** local or hosted? Is a sparse/lexical index needed for
  entity and acronym queries? (DR-12)
- **Generation model** and prompt isolation strategy (DR-13).
- **Vector/lexical store** for a small corpus: about 6.3k pages and about
  3.3M words. A single-node store is sufficient at this scale.
- **Interface:** is a web UI needed, or are an API/CLI enough?
