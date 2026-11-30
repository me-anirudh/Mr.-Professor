# Engineering Decision Logs

Chronological record of engineering decisions. **Every meaningful commit has
one entry**, added in the same commit it describes. Commits are identified by
date + exact subject; a commit's own hash is never recorded inside itself (it
can be looked up with `git log --grep "<subject>"`).

Entries are written at the time of the decision. They are never invented
retrospectively. Superseded decisions are not edited: a later entry
references and supersedes them.

Entry template:

```
## YYYY-MM-DD — `<exact commit subject>`
- **Problem:**
- **Implementation:**
- **Why:**
- **Alternatives considered:**
- **Files affected:**
- **Tests performed:**
- **Outcome:**
```

---

## 2026-11-16 — `chore: initialize repository with ignore rules and env template`

- **Problem:** `C:\Users\aasth\RAG` was an empty, non-version-controlled
  directory. The project will handle a 550 MB research-paper dataset, API keys,
  and large generated artifacts (embeddings, indexes, model weights), any of
  which could be committed by accident.
- **Implementation:**
  - `git init -b main` (default branch set per-repo; no global config touched).
  - Git identity configured **repo-locally** (`git config --local`) at the
    user's explicit instruction, because no global identity existed and global
    settings must not be changed.
  - `.gitignore` covering secrets (`.env*` except `.env.example`, key files),
    Python/Node environments and caches, build output, all PDFs and document
    binaries, `data/*` (except `data/README.md`), vector stores/indexes/DB
    files, embedding caches, model weights, eval outputs, logs, IDE/OS files.
  - Directory patterns that could collide with future source package names
    (`models/`, `build/`, `logs/`, `env/`, `tmp/`, ...) are **anchored to the
    repo root** (`/models/`) so e.g. `src/rag_papers/models/` stays tracked.
  - `.gitattributes`: LF normalisation (Windows host, cross-platform diffs),
    CRLF for `.bat/.cmd/.ps1`, binary handling for PDFs/images/weights.
  - `.env.example`: variable names with placeholder descriptions only.
    Provider-specific variables are marked *(future)*.
  - `data/README.md`: defines `data/` as git-ignored, reproducible, generated
    output only.
  - `Decisions.md` (this file) and `CODE_UNDERSTANDING.md` created.
- **Why:** Ignore rules must exist before the first file is staged; otherwise
  the first `git add .` risks committing secrets or data. The dataset is kept
  **outside** the repo (referenced via `DATASET_DIR`) so it cannot be committed
  and stays read-only. `*.pdf` is ignored globally as a second safety net.
- **Alternatives considered:**
  - Copy/symlink the dataset into `data/raw/`: rejected. It duplicates 550 MB,
    and symlinks on Windows need elevated rights. An env var is simpler.
  - Unanchored directory patterns (common templates): rejected because
    `models/` would silently ignore a future `src/rag_papers/models/` package.
  - Ignore `*.pdf` only under `data/`: rejected. A global rule is safer. If
    PDF test fixtures are ever needed, add an explicit `!tests/fixtures/*.pdf`
    exception with a Decisions entry.
- **Files affected:** `.gitignore`, `.gitattributes`, `.env.example`,
  `data/README.md`, `Decisions.md`, `CODE_UNDERSTANDING.md`.
- **Tests performed:** `git check-ignore --no-index` against 29 sample
  paths: 17 that must be ignored (`.env`, `.env.local`, `.venv/x`,
  `data/raw/a.txt`, `paper.pdf`, `models/w.bin`, `src/x/weights.safetensors`,
  `chroma/x`, `*.log`, `*.sqlite3`, ...) and 12 that must stay tracked
  (`.env.example`, `data/README.md`, `src/rag_papers/models/schema.py`,
  `src/rag_papers/build/x.py`, `src/rag_papers/logs.py`, `configs/app.yaml`,
  `evaluation/datasets/q.jsonl`, `.vscode/extensions.json`, ...). All 29
  behaved as expected. `git status` confirmed `.venv/` is not listed.
- **Outcome:** Repository initialised on `main` with safety rails in place
  before any code is committed.

---

## 2026-11-16 — `chore: establish project structure and baseline checks`

- **Problem:** Later phases need a place for code, tests and tooling, plus an
  automated way to enforce the rule that no secrets, papers or large binaries
  are ever committed. The technology stack must not be fixed before the
  dataset has been profiled.
- **Implementation:**
  - `pyproject.toml`: package `rag-papers` with a `src/` layout
    (`src/rag_papers/`) and **no runtime dependencies**. It has a `dev` extra
    (`pytest`, `ruff`). `requires-python = ">=3.11,<3.13"`. Ruff lint rules:
    E, F, W, I, B, UP, S (bandit security checks).
  - `src/rag_papers/__init__.py`: version string only. It has no RAG
    functionality.
  - `scripts/check_repo_hygiene.py`: stdlib-only pre-commit check. It
    inspects the **staged blobs** (`git show :<path>`), not the working tree,
    and flags:
    - `.env*` files other than `.env.example`
    - document, database, index, weight and key-file extensions
    - files inside env/cache directories
    - anything under `data/` except its README
    - files larger than 1 MB
    - high-confidence secret formats: Anthropic/OpenAI-style keys, AWS key
      IDs, GitHub and Hugging Face tokens, private-key blocks, and literal
      `*_API_KEY/SECRET/TOKEN/PASSWORD = <16+ chars>` assignments
  - `tests/test_smoke.py`: checks that the package imports.
  - `tests/test_repo_hygiene.py`: 17 tests for the checker, run in throwaway
    git repos under `tmp_path`, plus 14 parametrised regression cases for the
    real `.gitignore`.
  - Local `.venv` (Python 3.11.9), git-ignored.
- **Why:**
  - Python is a low-regret default for the data-processing and evaluation
    layer. The PDF-parsing, embedding and evaluation ecosystems are
    Python-first. Only the language and tooling are fixed. Frameworks, vector
    store, models and any frontend remain open until Phase 1/2.
  - Python 3.11 rather than the also-installed 3.14: many ML/PDF libraries do
    not yet ship wheels for 3.14. The `<3.13` cap is deliberate and should be
    revisited once dependencies are chosen.
  - `src/` layout stops tests from importing the working directory by
    accident.
  - The hygiene checker turns operating rule 9 into an executable gate.
    Scanning staged content catches a secret that was staged and then
    "fixed" only in the working tree.
- **Alternatives considered:**
  - Using `pre-commit` or `detect-secrets`: deferred. They add external
    dependencies and hook installation. The stdlib script can be wired into a
    `pre-commit` hook later without rewriting it.
  - Using `uv` or Poetry: neither is installed, while `pip` + `venv` are.
    pip avoids an extra tool now. A migration later is cheap.
  - Pre-creating `backend/`, `frontend/`, `evaluation/`, `deployment/`
    directories: rejected as speculative. Each will be created by the phase
    that needs it.
- **Files affected:** `pyproject.toml`, `src/rag_papers/__init__.py`,
  `scripts/check_repo_hygiene.py`, `tests/test_smoke.py`,
  `tests/test_repo_hygiene.py`, `Decisions.md`, `CODE_UNDERSTANDING.md`.
- **Tests performed:**
  - `pip install -e ".[dev]"` succeeded (pytest 9.2.0, ruff 0.17.5).
  - `pytest`: 32 passed.
  - `ruff check .`: clean.
  - `ruff format --check .`: clean.
  - `python scripts/check_repo_hygiene.py` on this repo's index: OK.
  - Setuptools warned that `README.md` was missing. The README is added in
    the next commit.
- **Outcome:** Installable, tested, lint-clean skeleton with an automated
  secret/dataset guard. No RAG code yet.

---

## 2026-11-16 — `docs: add project documentation foundation`

- **Problem:** The project must be recoverable entirely from its files. A
  new session (human or AI) needs to know what exists, why, and exactly how
  to resume, without relying on chat history.
- **Implementation:**
  - `README.md`: purpose, planned capabilities (every one marked *Not yet
    implemented*), prerequisites, setup, checks and directory structure.
  - `ARCHITECTURE.md`: section skeleton (context, offline/online pipelines,
    interfaces, data model, evaluation, security, deployment, open
    questions). Every design cell is *TBD*.
  - `PROJECT_STATE.md`: objective, dataset location and the shallow facts
    observed about it, phase status, completed work, decisions summary, Git
    status, environment versions, outstanding issues, exact resume commands,
    and a concrete Phase 1 plan.
  - `CODE_UNDERSTANDING.md`: documentation map added.
- **Why:** These files split the memory roles cleanly:
  - `PROJECT_STATE.md`: where we are
  - `Decisions.md`: why
  - `CODE_UNDERSTANDING.md`: how the code works
  - `ARCHITECTURE.md`: the target design

  The architecture is left as a placeholder on purpose. Choosing parsers,
  stores or models before profiling the PDFs would be guesswork.
- **Dataset facts recorded:** only a shallow, read-only listing was done in
  Phase 0. It found 212 sub-directories named by arXiv ID, each containing
  exactly one `paper.pdf` (212 PDFs, about 550 MB, no other file types). The
  PDFs were not opened or parsed.
- **Alternatives considered:** a `docs/` directory for these files was
  rejected for now. The four top-level documents are what a resuming session
  looks for first. Phase-specific reports can go in `docs/` later.
- **Files affected:** `README.md`, `ARCHITECTURE.md`, `PROJECT_STATE.md`,
  `CODE_UNDERSTANDING.md`, `Decisions.md`.
- **Tests performed:**
  - `pytest`: all tests pass.
  - `ruff check .` and `ruff format --check .`: clean.
  - `pip install -e ".[dev]"` re-run with no missing-README warning.
  - Hygiene check on the staged index: OK.
  - Manual review that no document claims an unimplemented feature works.
- **Outcome:** Phase 0 complete. The next phase is dataset profiling (see
  `PROJECT_STATE.md`).

---

## 2026-11-16 — `feat(config): add settings loader with dataset path validation`

- **Problem:** Phase 1 scripts need the dataset path. Every script must refuse
  to run if that path is wrong, if it points into the repo (risking a commit),
  or if output would be written into the read-only dataset.
- **Implementation:**
  - `src/rag_papers/config.py`: `load_settings()` reads `.env` via
    `python-dotenv`; real environment variables take precedence. It
    validates `DATASET_DIR` (set, not a placeholder, exists, outside the
    repo), `DATA_DIR` (resolved from the repo root, not inside the dataset)
    and `LOG_LEVEL`.
  - `pyproject.toml`: `python-dotenv` becomes the first core dependency.
  - New extras: `profiling` (PyMuPDF, pymupdf4llm, pypdf, numpy,
    scikit-learn, defusedxml) and `parser-eval` (Docling).
  - A local `.env` was created with the dataset path. It is git-ignored and
    not committed.
- **Why:**
  - Fail-fast validation enforces the read-only dataset policy in code
    rather than by convention.
  - Profiling libraries live in an extra because they are analysis tools;
    the production parser has not been chosen.
  - Docling is isolated because it pulls in PyTorch and model weights.
- **Alternatives considered:**
  - `pydantic-settings`: heavier than needed for three fields.
  - A hand-written `.env` parser: re-implements quoting and escaping that
    `python-dotenv` already handles correctly.
- **Files affected:** `src/rag_papers/config.py`, `tests/test_config.py`,
  `pyproject.toml`, `CODE_UNDERSTANDING.md`, `Decisions.md`.
- **Tests performed:**
  - `pytest tests/test_config.py`: 9 passed. Covered: valid settings,
    `.env` vs environment precedence, placeholder and missing paths, dataset
    inside the repo, `DATA_DIR` inside the dataset, bad log level, and an
    integration check of the real `.env`.
  - `ruff check` and `ruff format --check`: clean.
- **Outcome:** Validated configuration is available to all profiling
  scripts.

---

## 2026-11-16 — `feat(profiling): add dataset file inventory with validity and exact-duplicate checks`

- **Problem:** The real document count, formats, validity and duplicates had
  to be established from the files themselves, without assuming 212 PDFs.
- **Implementation:**
  - `rag_papers.profiling.inventory`: walks all files (not only `*.pdf`).
    - Detects type from magic bytes.
    - Computes SHA-256 hashes.
    - Checks the PDF header version and the `%%EOF` trailer.
    - Opens every PDF with two independent parsers (PyMuPDF/MuPDF and
      pypdf) and cross-checks page counts.
    - Parses arXiv IDs from directory names.
    - Groups files by hash to find exact duplicates.
  - `scripts/profile_dataset.py`: staged CLI. This commit adds the
    `inventory` stage, which writes JSON, CSV and a summary to
    `data/profile/`.
- **Why:**
  - Magic-byte detection catches mislabelled files.
  - Two parsers distinguish "corrupt file" from "parser bug".
  - Hashing over all files, not only PDFs, is the only reliable
    exact-duplicate test.
- **Alternatives considered:** trusting file extensions, or a single
  parser. Both were rejected because they can hide corrupted or mislabelled
  files.
- **Files affected:** `src/rag_papers/profiling/__init__.py`,
  `src/rag_papers/profiling/inventory.py`, `scripts/profile_dataset.py`,
  `tests/conftest.py`, `tests/test_inventory.py`, `CODE_UNDERSTANDING.md`,
  `Decisions.md`.
- **Tests performed:**
  - `tests/test_inventory.py` (5 tests, synthetic dataset). Covered: a valid
    PDF; an exact copy; an arXiv `vN` directory; a `.pdf` with non-PDF bytes;
    a truncated PDF (no `%%EOF`); a non-arXiv directory with a `.txt`; an
    empty directory; and a check that discovery does not change any mtime or
    size.
  - Real run took 32 s. Results:
    - 212 files, all `.pdf` by extension and by magic bytes.
    - 212 valid PDFs; 0 invalid, encrypted or missing `%%EOF`.
    - 0 page-count disagreements between PyMuPDF and pypdf.
    - 575,513,658 bytes in total. Smallest file 129,961 B, median
      1,258,921 B, largest 39,927,761 B.
    - PDF versions: 1.7 ×148, 1.5 ×60, 1.4 ×2, 1.6 ×2.
    - 212 directories, each with exactly 1 file and each named by a distinct
      arXiv ID with no version suffix.
    - 0 exact-duplicate groups.
- **Outcome:** File-level ground truth established: 212 readable,
  non-duplicate PDFs.

---

## 2026-11-16 — `feat(profiling): add per-document PDF profiler for metadata, structure, content and extraction quality`

- **Problem:** Architecture choices (parser, OCR, chunking, metadata,
  citations) need measured per-document evidence. That means metadata
  availability, section structure, content types and extraction defects for
  all 212 PDFs, not impressions from a few papers.
- **Implementation:**
  - `rag_papers.profiling.pdf_profile.profile_pdf()`: a single span-level
    PyMuPDF pass per page. It produces a profile JSON and page-marked plain
    text; field families are listed in `CODE_UNDERSTANDING.md`.
  - `profile` stage in `scripts/profile_dataset.py`: process-pool parallel,
    per-document error capture, `--only` subset flag.
  - The full extracted text goes to git-ignored `data/profile/text/` (23 MB)
    and is never committed.
- **Why:**
  - PyMuPDF is fast (60 s for 212 PDFs) and exposes the font, size, flags,
    bbox and direction needed to measure structure and quality.
  - Every heuristic is named as such so it cannot be mistaken for verified
    metadata.
- **Calibration against real papers.** Each issue was found by inspecting
  actual output and fixed before the full run was accepted:
  1. **Section numbers as separate lines.** In LaTeX PDFs, "1" and
     "Introduction" are separate lines. Numbered headings and subsections
     were missed, so bare numbers are now merged with the title on the same
     baseline.
  2. **References region.** It ran to the end of the document, giving 252
     "references" for a paper with 26. It now ends at the next detected
     heading. Bracketed-label style (`[Nye et al., 2021]`) was added.
  3. **Captions.** LaTeX often sets "Figure 1" as its own span with no
     colon. The pattern now accepts end-of-line or a capitalised word,
     which excludes prose like "Figure 3 shows".
  4. **Equation numbers.** These are standalone right-aligned `(n)` lines
     in a non-math font, and are now counted.
  5. **Ligatures.** Characters like U+FB01 broke heading matching
     ("speciﬁed"). Headings are now NFKC-normalised.
  6. **Title block.** Author names on page 1 were detected as headings.
     Lines before "Abstract" are now skipped.
  7. **STIX fonts.** STIXGeneral (a body font) matched the math-font
     pattern and gave a 0.99 math ratio for 3 papers. Only STIX
     Math/Size/Integral fonts count now; the maximum ratio is 0.12.
  8. **Glyph-by-glyph text.** 2412.04984 extracts one character per line on
     56 of 72 pages, giving a plausible-word ratio of 0.14. The new
     `fragmented_pages` metric makes this measurable.
  9. **MuPDF warnings.** These went to stderr and are now captured per
     document (`mupdf_warnings`).
  10. **Unicode escapes.** The Write tool had converted `\uXXXX` escapes
      into literal (including private-use) characters. They were rewritten
      as ASCII escapes and verified by assertions.
- **Alternatives considered:**
  - Parsing with pdfplumber/pdfminer: about 10–50× slower, and its
    character-level output adds no signal needed here.
  - Running Docling on all 212: hours on CPU. It is reserved for the sampled
    comparison.
  - Per-page `find_tables()`: too slow for the full corpus. Table presence is
    measured by caption counts here; table fidelity goes to the sampled
    comparison.
- **Files affected:** `src/rag_papers/profiling/pdf_profile.py`,
  `scripts/profile_dataset.py`, `tests/test_pdf_profile.py`,
  `CODE_UNDERSTANDING.md`, `Decisions.md`.
- **Tests performed:**
  - `tests/test_pdf_profile.py` (16 tests). Covered: arXiv stamp, title,
    abstract and DOI extraction; canonical sections including appendix after
    the bibliography; numeric reference counting; figure, table and
    algorithm captions; standalone equation numbers; injection phrases;
    `digital` vs `mixed` (synthetic image-only page); 10 heading
    canonicalisations including ligature cases; section-number merging; and
    fragmented-page detection.
  - Full suite: 62 passed. `ruff check` and `ruff format`: clean.
  - Real run: 212/212 profiled, 0 failures. Outliers were spot-checked
    manually against the PDFs (items 1–8 above).
- **Outcome:** Reproducible per-document evidence for all 212 PDFs.
  Aggregation and reporting follow in later commits.

---

## 2026-11-16 — `feat(profiling): add arXiv registry metadata enrichment`

- **Problem:** PDFs carry incomplete metadata.
  - PDF Info title: 173/212.
  - PDF Info author: 175/212, but often a single field and not parsed.
  - DOIs: 3/212.
  - Heuristic abstracts: 196/212.

  The task requires verified title, authors, year, DOI, venue and
  identifiers, recorded as missing rather than guessed. Every document is
  identified by an arXiv ID (verified in the inventory), and the arXiv
  registry is the authoritative public source for those IDs.
- **Implementation:**
  - `rag_papers.profiling.arxiv_meta`: batched queries (50 IDs per request)
    to `export.arxiv.org/api/query`, at least 3.1 s apart per arXiv API
    guidance.
  - Generic User-Agent; only public arXiv IDs are sent.
  - Raw Atom responses are cached in `data/profile/arxiv_raw/`, so re-runs
    are offline and reproducible.
  - XML is parsed with `defusedxml`, because the response is untrusted
    input.
  - New `arxiv` CLI stage writes `data/profile/arxiv_metadata.json`.
  - `certifi` added to the `profiling` extra.
- **TLS:** The first request failed with `CERTIFICATE_VERIFY_FAILED`. The
  python.org Windows build does not consult the Windows certificate store.
  The fix is an explicit `ssl` context backed by `certifi`'s CA bundle.
  Certificate verification is **not** disabled.
- **Results (verified, 212/212 IDs resolved):**
  - **Titles.** The PDF title heuristic matches the registry title
    (normalised similarity ≥0.95) for 201/212. The PDF Info title matches
    for 171/173 that have one.
  - **Abstracts.** Of 196 heuristic abstracts, 163 match at ≥0.9 and 175 at
    ≥0.7.
  - **Versions.** 13 PDFs are an older version than arXiv's latest, and 7
    PDFs have no arXiv stamp. For at least 2 older-version PDFs
    (2605.12798, 2610.00392) the *title changed* between versions. That
    explains the largest title/abstract "mismatches": they are version
    differences, not extraction errors.
  - **Categories.** The stamp category equals the registry primary category
    for all 205 stamped PDFs.
  - **Publication venue.** DOI is present for 7 papers and journal_ref for
    5. Venue information mostly appears in the free-text `comment` (114
    papers), e.g. ICML 16, NeurIPS 10, Workshop 10.
  - **Dates.** Published years: 2016–2021 (5), 2022 (4), 2023 (10),
    2024 (18), 2025 (59), 2026 (116). The arXiv-ID year matches the
    published year for all 212.
- **Why:** Registry metadata is the verified layer. PDF-extracted fields
  remain a separate, heuristic layer. Version information directly affects
  citation correctness: registry metadata describes the *latest* version,
  while the PDF in the corpus may be older.
- **Alternatives considered:**
  - Semantic Scholar or Crossref: better venue and DOI coverage, but a
    second external dependency. arXiv is the authority for these IDs, so
    other registries were deferred.
  - Disabling TLS verification: rejected outright.
  - Scraping arXiv HTML pages: against the API's intended use.
- **Files affected:** `src/rag_papers/profiling/arxiv_meta.py`,
  `tests/test_arxiv_meta.py`, `scripts/profile_dataset.py` (`arxiv` stage),
  `pyproject.toml`, `CODE_UNDERSTANDING.md`, `Decisions.md`.
- **Tests performed:**
  - `tests/test_arxiv_meta.py` (3 tests). Covered: Atom parsing with
    whitespace normalisation, skipping error entries, rejection of DTD
    entities by defusedxml, batching, request spacing, User-Agent header,
    and full cache reuse with zero network calls on the second run.
  - The real fetch resolved 212/212 IDs. A re-run is served from the cache.
- **Outcome:** A verified metadata layer for all 212 papers, plus
  measurements of how far the PDF-derived metadata can be trusted.

---

## 2026-11-16 — `style(profiling): place S310 suppression on the arXiv request line`

- **Problem:** The commit `feat(profiling): add arXiv registry metadata
  enrichment` was made after running its tests but **without** running
  `ruff check`. Ruff reports S310 (URL-open audit) on the
  `urllib.request.Request(...)` line. The `noqa` comment had been placed on
  the following `opener(...)` line, so the committed code was not
  lint-clean.
- **Implementation:** The fixed HTTPS URL is built on its own line and the
  `# noqa: S310` sits on the `Request(...)` line that triggers the rule. The
  stale suppression was removed.
- **Why:** Committed code must pass the documented checks. The process gap
  is closed by running the full check set (ruff check, ruff format --check,
  pytest, hygiene) before every commit, not only the unit's tests.
- **Files affected:** `src/rag_papers/profiling/arxiv_meta.py`,
  `Decisions.md`.
- **Tests performed:**
  - `ruff check .` clean.
  - `ruff format --check .` clean.
  - `pytest tests/test_arxiv_meta.py`: 3 passed.
- **Outcome:** The arXiv client is lint-clean, and behaviour is unchanged.

---

## 2026-11-16 — `feat(profiling): measure structured-extraction text loss per page`

- **Problem:** The sampled parser comparison showed that on 2412.04984,
  sorted PyMuPDF and pymupdf4llm produced about 66k characters while plain
  PyMuPDF (117k) and pypdf (125k) produced roughly twice as many.
  Inspecting page 30 showed what happens:
  - `get_text("dict")`/`rawdict` (and therefore `sort=True` and pymupdf4llm)
    see only **50** characters.
  - Plain `get_text()` sees **3,363**, one glyph per line.
  - pypdf sees them with broken spacing ("r e v ealed").

  Toggling every text-extraction flag did not change the `dict` result.
  This is silent text loss in structure-based extraction, and it also
  affects the profiler's own heading and font statistics, which are
  computed from `dict` output.
- **Implementation:** `profile_pdf()` records per page `dict_chars` (sum of
  structured line characters) next to `chars` (plain text). A new
  document-level `structured_text_loss_pages` counts pages where
  `chars > 200` and `dict_chars < 0.5 * chars`.
- **Results (full corpus):**
  - **One** document is affected: 2412.04984, on 45 of 72 pages.
  - Corpus-wide, structured extraction sees 18,772,730 of 18,870,046
    plain-text characters (99.48%).

  The loss is a known, isolated defect, not a systemic one.
- **Why:** A parser that silently drops text is the most dangerous failure
  for RAG: nothing errors, and the content is simply unretrievable. The
  metric makes the failure detectable per page, so a future ingestion
  pipeline can run the same check and fall back to another extractor.
- **Alternatives considered:**
  - Debugging MuPDF internals: out of scope for profiling.
  - Treating the plain-text count as ground truth: plain text is itself
    fragmented on these pages, so it is used only as a lower bound on what
    exists.
- **Files affected:** `src/rag_papers/profiling/pdf_profile.py`,
  `tests/test_pdf_profile.py`, `CODE_UNDERSTANDING.md`, `Decisions.md`.
- **Tests performed:**
  - New test asserting `dict_chars ≥ 0.9 × chars` and zero loss pages on a
    normal synthetic PDF.
  - Full suite: 83 passed. `ruff check` and `ruff format --check`: clean.
  - Full re-profile: 212/212.
- **Outcome:** Extraction loss is measured for every page of the corpus.

---

## 2026-11-16 — `feat(profiling): add near-duplicate, version, boilerplate and research-domain analysis`

- **Problem:** The task requires the following, without deleting anything:
  - near-duplicates, versions and preprint-vs-published identification
  - incomplete, corrupted or poorly extracted documents
  - research domain, terminology, entities, methods and benchmarks, with
    inferred categories kept separate from verified metadata
- **Implementation:**
  - **`rag_papers.profiling.duplicates`**
    - Shingle Jaccard and containment over word 5-grams.
    - Title similarity, using registry titles where available.
    - Most-overlapping partner per document.
    - Boilerplate report (8-grams shared by more than 3 documents) and
      known-template detection.
    - Per-document `quality_flags`.
  - **`rag_papers.profiling.domain`**
    - Curated-pattern document frequencies (verified string presence).
    - Auto-discovered benchmark candidates.
    - Top phrases.
    - Deterministic TF-IDF + KMeans with silhouette-chosen k.
  - CLI stages `duplicates` and `domain`.
- **Why containment, not only Jaccard:** a short paper fully contained in a
  longer one has low Jaccard but containment near 1. Containment is the
  right signal for versions and extended papers.
- **Findings (verified by inspecting the matched documents):**
  - **Exact duplicates:** 0.
  - **True near-duplicate text:** none.
    - 181/212 documents share less than 5% of shingles with any other
      document.
    - The highest overlap is 0.36 containment: *International AI Safety
      Report 2025: Second Key Update* vs *International AI Safety Report
      2026*. These are related editions of a report series with the same
      lead authors, not duplicates.
  - **Title-only near-matches:** 3 pairs, all distinct safe-RL papers with
    similar titles (CVPO, CCPO, CSPO). Two share an author.
  - **Template boilerplate:** 2506.07736 (RSafe) and 2506.21584 (alignment
    faking) overlap at 0.30 containment despite unrelated topics. Checking
    the shared 8-grams showed it is the **NeurIPS paper checklist**, found
    verbatim in 4 documents. Across the corpus, only 3 documents have more
    than 5% of their 8-grams shared with more than 3 documents (maximum
    10.9%).
  - **Versions:** 13 PDFs are older than arXiv's latest version.
    Preprint-vs-published cannot be fully established: only 5 journal_refs
    and 7 DOIs exist in the registry.
  - **Quality flags:** 45 documents have at least one flag. Counts:
    - 13 no bibliography heading
    - 13 older version
    - 7 no arXiv stamp
    - 5 non-academic structure
    - 4 shorter than 8 pages
    - 1 glyph-fragmented with structured loss (2412.04984)
    - 1 truncated stream (2610.00839)
    - 1 image-only page
    - several math-heavy papers with plausible-word ratio 0.70–0.79 or
      garbage ratio above 0.002
  - **Domain clusters:** k=11 by silhouette, but every silhouette is
    ≤0.035, so topics overlap heavily and clusters must not be used as hard
    categories. Largest clusters by top terms:
    - agents/tool use/prompt injection: 56
    - jailbreaks: 41
    - privacy/attacks: 25
    - deception/backdoors/alignment faking: 20
    - frontier-model governance and dangerous capabilities: 15
    - CoT monitoring: 12
    - emergent misalignment: 12
    - safe RL: 10
    - sparse autoencoders: 9
    - weak-to-strong generalisation: 9
    - autonomous driving/VLMs: 3
  - **Hyphenation artifact:** the phrase "mod els" occurs in 57 documents.
    It is a line-end hyphenation artifact ("mod-⏎els"), direct evidence that
    de-hyphenation is required.
  - **Auto-discovered benchmark candidates** are mostly noise ("Recent",
    "For"). The curated list is the reliable signal.
- **Alternatives considered:**
  - Embedding-based clustering: rejected for now, because it would
    pre-empt the Phase 2 embedding choice and add a model download.
  - LDA: less stable on 212 long documents than TF-IDF + KMeans with a
    fixed seed.
  - MinHash LSH: unnecessary at 22,366 pairs, where exact set intersection
    takes a few minutes.
- **Files affected:** `src/rag_papers/profiling/duplicates.py`,
  `src/rag_papers/profiling/domain.py`, `scripts/profile_dataset.py`,
  `tests/test_duplicates_domain.py`, `CODE_UNDERSTANDING.md`,
  `Decisions.md`.
- **Tests performed:**
  - `tests/test_duplicates_domain.py` (8 tests). Covered: Jaccard and
    containment for identical, partial and disjoint texts; shingle
    normalisation; text- and title-based pair detection; quality flags,
    including the older version and truncated stream; boilerplate and
    template detection; bibliography cut-off; document-frequency semantics;
    and clustering determinism (same output twice, recovers 3 planted
    topics).
  - Full suite: 83 passed. Ruff: clean.
  - Real runs completed. `duplicates` took about 3.8 min while Docling ran
    concurrently.
- **Outcome:** Duplicate and version status, quality outliers and topic
  structure are established with reproducible outputs.

---

## 2026-11-16 — `feat(profiling): add sampled PDF parser comparison harness`

- **Problem:** The task requires deeper extraction experiments on
  representative papers and a comparison of parsing approaches, including
  Docling. It must measure reading order, headings, equations, tables, page
  boundaries, header/footer noise and references. Opinions about parsers
  must be replaced with measurements against parser-independent ground
  truth.
- **Implementation:**
  - `scripts/compare_parsers.py` runs pypdf, PyMuPDF `get_text()`, PyMuPDF
    `sort=True`, pymupdf4llm (Markdown) and Docling (OCR off, table
    structure on) on an 8-paper sample.
    - Each sample paper was chosen from profile statistics for one risk
      factor: typical single-column paper, most equations, most tables,
      two-column, glyph-fragmented, Word report, Chrome HTML print, highest
      garbage ratio.
    - The first ≤40 pages are used, identically for every parser.
  - `rag_papers.profiling.extraction_eval` holds the metrics. Ground truth
    comes from the PDF outline (heading text, Markdown heading and order
    recall) and from **geometric two-column order** (paragraph openings
    sorted left column then right column from block coordinates). There are
    also intrinsic counts: Markdown tables, Docling formula placeholders,
    one-character lines, plausible words, margin-noise lines, bibliography
    years and U+FFFD.
- **Why:**
  - Outline titles and block geometry are independent of every parser
    under test, so the comparison is not circular.
  - Fixed page ranges make character counts and timings comparable.
- **Alternatives considered:**
  - Manual reading only: not reproducible.
  - Comparing parsers against each other (e.g. agreement with pypdf):
    circular.
  - GROBID (strong on references and metadata): needs a multi-GB Docker
    image. Deferred, because the arXiv registry already supplies
    authoritative metadata.
  - Docling formula enrichment (a VLM model): impractical on this CPU-only
    host. Recorded as an open question.
- **Files affected:** `scripts/compare_parsers.py`,
  `src/rag_papers/profiling/extraction_eval.py`,
  `tests/test_extraction_eval.py`, `CODE_UNDERSTANDING.md`, `Decisions.md`.
- **Tests performed:** `tests/test_extraction_eval.py` (9 tests). Covered:
  heading normalisation with ligatures; heading recall, markup and order;
  missing-outline handling; GFM table counting including `:--` delimiters;
  fragmentation and word plausibility; margin noise and bibliography years;
  formula placeholders; and column-order scoring for correct, swapped and
  empty references. The full suite and ruff were clean before committing.
  Experiment results are recorded in the report commit.
- **Outcome:** A reproducible, extensible parser experiment. Phase 2 can
  re-run it for any candidate parser.

---

## 2026-11-16 — `feat(profiling): generate dataset reports from profiling outputs`

- **Problem:** The task requires a detailed human report with 13 required
  sections, plus machine-readable outputs: a JSON metadata manifest, a CSV
  inventory and an extraction-quality summary. Two constraints apply:
  - Statistics must be produced by code, not typed in.
  - Reports must not contain unnecessary copies of the papers.
- **Implementation:**
  - `rag_papers.profiling.report` builds the manifest, CSVs and summaries.
  - `rag_papers.profiling.report_markdown` renders
    `docs/DATASET_PROFILE.md`.
  - CLI stage `report`.
  - Manifest field prefixes encode provenance: `registry_`, `pdf_`,
    `heuristic_`, `inferred_`.
  - Abstracts are cut to a 200-character snippet. Output is deterministic
    (no timestamps, stable order, LF line endings).
  - Narrative sentences interpolate computed values. Statements from manual
    page inspection are marked *(inspected)* and name the document and page.
  - The two-column reading-order comparison only uses sampled documents
    with ≥20 geometric reference paragraphs.
  - `domain.cluster()` now returns "skipped" for corpora too small to
    cluster instead of failing.
  - `report_markdown.py` is exempted from E501 in `pyproject.toml`, because
    its long lines are Markdown table labels.
- **Review corrections before commit** (found by reading the generated
  report against the data):
  1. The aggregate "worst column order" initially included DPO, which has
     only 4 two-column reference paragraphs (0.667). That unfairly penalised
     native-order parsers, so it is now restricted to ≥20 paragraphs. Native
     order then scores 0.99 for pypdf, PyMuPDF and Docling, 0.984 for
     pymupdf4llm, and 0.862 for `sort=True`.
  2. "Outline titles survive as text in every parser" was false for
     2412.04984. There, only pypdf keeps all of them; the others recall
     0.765. The statement was corrected.
- **Why:** Generating the report makes it reproducible and keeps narrative
  and numbers consistent after re-runs. Provenance prefixes keep inferred
  data from being mistaken for metadata.
- **Alternatives considered:**
  - A hand-written report: rejected, because it is not reproducible and
    drifts from the data.
  - A Jinja template: an extra dependency for a single document.
- **Files affected:** `src/rag_papers/profiling/report.py`,
  `src/rag_papers/profiling/report_markdown.py`,
  `src/rag_papers/profiling/domain.py`, `scripts/profile_dataset.py`,
  `tests/test_report.py`, `pyproject.toml`, `CODE_UNDERSTANDING.md`,
  `Decisions.md`.
- **Tests performed:**
  - `tests/test_report.py` (4 tests) runs an end-to-end 9-paper synthetic
    corpus. It checks ID/SHA/page consistency across manifest, inventory and
    quality CSV; that registry fields are recorded as missing when absent;
    that all 13 sections are present; byte-identical regeneration; files
    under 1 MB; and no body text in any output.
  - Real-corpus regeneration was diff-identical on a second run.
  - Full suite: 91 passed. Ruff: clean.
- **Outcome:** One command regenerates every Phase 1 report from the
  profiling data.

---

## 2026-11-17 — `docs: add dataset profile report and phase 1 findings`

- **Problem:** Phase 1 must end with the generated dataset reports
  committed, the requirements derived from them written up without
  selecting technology, and the project state recorded so that Phase 2 can
  resume from files alone.
- **Implementation:**
  - **Generated reports:** `docs/DATASET_PROFILE.md` and `docs/dataset/`
    (`manifest.json`, `inventory.csv`, `extraction_quality.csv`,
    `corpus_summary.json`, `parser_comparison.json`,
    `domain_summary.json`, `duplicates_summary.json`). All are produced by
    `scripts/profile_dataset.py report` and are under 1 MB each; the
    largest is the manifest at 428 KB.
  - **ARCHITECTURE.md:** dataset-derived requirements DR-1 to DR-14, each
    with its evidence. The pipeline tables reference requirements, and the
    Phase 2 open questions are listed. **No technology is chosen.**
  - **PROJECT_STATE.md:** verified findings, Phase 1 marked complete,
    commit list, environment, outstanding issues, exact resume steps and
    the Phase 2 plan.
  - **README.md:** Phase 1 status and profiling commands.
  - **CODE_UNDERSTANDING.md:** component status and testing.
  - **`tests/test_committed_reports.py`:** integrity checks for the
    committed reports. IDs, hashes, sizes and counts must agree across the
    manifest, CSVs and summary. When `DATASET_DIR` is configured, the file
    count, every file size and about 5 SHA-256 hashes are re-checked against
    the dataset on disk.
- **Docling timing caveat:** Docling ran concurrently with the
  `duplicates` and `domain` stages during 2610.00327 (5,170 s for 35 pages)
  and with a short reproducibility run during 2610.01995 (2,168 s for 38
  pages). Absolute times for those two papers are inflated. The conclusion
  stands that Docling on CPU is one to three orders of magnitude slower than
  text extraction: uncontended papers ran at 2.7–5.4 s/page against
  ≤0.15 s/page for text extraction.
- **Why:** Committing the generated reports gives reviewers and later phases
  the findings without re-running a 10-minute pipeline, while the tests and
  the deterministic generator keep them honest. Keeping requirements
  separate from technology choices follows the phase boundary.
- **Alternatives considered:** keeping the reports only in `data/`
  (git-ignored). Rejected, because the findings are the deliverable of this
  phase and must be versioned.
- **Files affected:** `docs/DATASET_PROFILE.md`, `docs/dataset/*`,
  `ARCHITECTURE.md`, `PROJECT_STATE.md`, `README.md`,
  `CODE_UNDERSTANDING.md`, `tests/test_committed_reports.py`,
  `Decisions.md`.
- **Tests performed:**
  - Full suite: 91 passed, including 4 committed-report integrity tests run
    against the real dataset.
  - `ruff check` and `ruff format --check`: clean.
  - The report was regenerated twice and was diff-identical.
  - The inventory and arxiv stages were re-run: byte-identical outputs
    apart from the timestamp.
  - Hygiene check on the staged index.
- **Outcome:** Phase 1 complete. Next is Phase 2, architecture and
  technology selection.

---

## 2026-11-17 — `build(deploy): add PostgreSQL 17 + pgvector + pg_textsearch compose scaffolding`

- **Problem:** The owner mandated pgvector. Phase 2 measurements (see the
  retrieval benchmark commit) show lexical BM25 is the strongest single
  retriever on this corpus. Production needs one Postgres that provides
  both, reproducibly, on a single local node.
- **Implementation:**
  - **`deploy/postgres/Dockerfile`:** built from
    `pgvector/pgvector:0.8.7-pg17-bookworm`. That tag was confirmed on Docker
    Hub (last updated 2026-11-12); 0.8.7 is the latest version in the
    pgvector README.
    - It compiles **pg_textsearch v1.5.1** (released 2026-10-02, PostgreSQL
      licence; supports PG 17/18) from the release source tarball.
    - The build verifies the tarball's SHA-256
      (`5b90a160…7493d5b`), computed by downloading it once on 2026-11-17.
    - It uses a multi-stage build so compilers do not ship in the runtime
      image.
  - **`deploy/docker-compose.yml`:**
    - Defines the `db` service only.
    - Sets `shared_preload_libraries=pg_textsearch`, which the
      pg_textsearch README requires.
    - Caps memory for the 15.5 GB host: `pg_textsearch.memory_limit=256MB`,
      `shared_buffers=512MB`, `maintenance_work_mem=256MB`.
    - Binds the port to loopback only, requires `POSTGRES_PASSWORD`
      (`:?` guard), and adds a healthcheck and a named volume.
- **Why:**
  - Using the official pgvector image avoids compiling pgvector ourselves.
  - Building pg_textsearch from pinned, checksummed source is the only
    supported path in a Debian image, since its prebuilt release zips have
    an undocumented layout.
  - PG 17 rather than 18: the pgvector image line and pg_textsearch both
    support 17, and 17 is the more conservative choice for a first
    deployment.
- **Alternatives considered:**
  - ParadeDB image (`pg_search`): AGPL licence and a heavier extension.
  - Timescale/Tiger images: they bundle more than we need.
  - Built-in full-text search only: it is not BM25. It stays as the
    fallback (migration 0001).
- **Files affected:** `deploy/postgres/Dockerfile`,
  `deploy/docker-compose.yml`, `CODE_UNDERSTANDING.md`, `Decisions.md`.
- **Tests performed:**
  - `docker compose -f deploy/docker-compose.yml config` succeeded with a
    dummy `POSTGRES_PASSWORD`; the YAML parses and the variables resolve.
  - **Not tested:** the image build and container start. The Docker daemon
    cannot run because WSL is not installed on this Windows Home machine;
    installing it is the owner's decision (admin rights, reboot).
- **Outcome:** Deployable database definition, statically validated. Live
  validation is roadmap milestone M0.

---

## 2026-11-17 — `feat(db): add pgvector schema migrations, migration runner and service settings`

- **Problem:** The architecture (ARCHITECTURE.md §7) needs a concrete,
  tested data model before ingestion (M1) starts. It must:
  - have verified-metadata tables
  - store content-addressed file versions
  - record per-page quality gates
  - hold a section tree and typed parent–child chunks
  - store embeddings and lexical indexes
  - hold conversations, citations and retrieval traces

  Service configuration (database, models, retrieval parameters) has to be
  validated without ever handling secrets.
- **Implementation:**
  - **`db/migrations/0001_core_schema.sql`** (portable PG 16+): the tables
    above, with CHECK constraints on arXiv IDs, chunk and section types,
    page ranges and SHA-256 format. A partial unique index keeps one
    *active* file per paper. A generated English `tsvector` plus GIN index
    is the always-available lexical fallback. Cascades run from papers to
    files to sections and chunks.
  - **`0002_embeddings.sql`:** `vector(384)` for the model selected in
    Phase 2 (bge-small-en-v1.5), an HNSW cosine index with defaults, and
    rows keyed by `(chunk_id, model_id)` so models can coexist during a
    migration.
  - **`0003_bm25_pg_textsearch.sql`:** a pg_textsearch `bm25` index,
    declared with `-- requires-extension: pg_textsearch`.
  - **`rag_papers.db.migrate`:** an ordered, checksum-recorded,
    one-transaction-per-file runner. It rejects edited applied migrations,
    and it skips (without recording) migrations whose extension isn't
    available. Run with `python -m rag_papers.db.migrate`.
  - **`load_service_settings()`:** `DATABASE_URL` (excluded from `repr`),
    model ids, effort, and `RetrievalParams`. Validation covers the URL
    scheme, effort values, dimensions ≤ 2,000 (the pgvector HNSW `vector`
    limit), integer ranges and pool consistency. **Reranking is off by
    default** (`reranker_model=None`), following the benchmark.
  - **`.env.example`:** rewritten for the selected stack. Obsolete
    hosted-embedding and external vector-DB variables are removed;
    database, model and retrieval variables are added, plus
    `HF_HUB_DISABLE_XET=1`.
  - **`pyproject.toml`:** `psycopg[binary]` is now a core dependency, and
    `pgserver` is added to the dev extra.
- **Why:**
  - SQL migrations rather than an ORM: the hybrid queries (`<=>`, `<@>`,
    `@@`) are clearer in SQL, and there is no model class hierarchy to keep
    in sync. A small runner is fully auditable, whereas Alembic adds
    ORM-oriented machinery we wouldn't use.
  - Optional-extension skipping lets one migration set serve both the
    pgserver test DB and the Docker image.
  - Secrets stay out of settings because the Anthropic SDK resolves its own
    credentials.
- **Bug found by tests and fixed before commit:** the runner's initial reads
  opened an implicit transaction, so each `conn.transaction()` became a
  SAVEPOINT inside it. A later failure plus the caller's rollback then
  undid migrations already reported as applied. The runner now commits
  before applying, so each migration is its own top-level transaction.
- **Alternatives considered:**
  - Alembic: autogenerate isn't useful without an ORM.
  - SQLAlchemy Core: an extra abstraction over psycopg for little gain.
  - `halfvec`: unnecessary at 384 dimensions, and unavailable in the test
    DB's pgvector 0.6.2.
  - IVFFlat: needs training data and list tuning; HNSW is the pgvector
    default recommendation for recall/speed.
- **Files affected:** `db/migrations/0001_core_schema.sql`,
  `0002_embeddings.sql`, `0003_bm25_pg_textsearch.sql`,
  `src/rag_papers/db/__init__.py`, `src/rag_papers/db/migrate.py`,
  `src/rag_papers/config.py`, `tests/test_db_schema.py`,
  `tests/test_config.py`, `.env.example`, `pyproject.toml`,
  `CODE_UNDERSTANDING.md`, `Decisions.md`.
- **Tests performed:** 27 passed in `tests/test_db_schema.py` and
  `tests/test_config.py`.
  - **Against real PostgreSQL 16.2 + pgvector 0.6.2 (pgserver):**
    - applying migrations, and idempotency on a re-run
    - 0003 skipped because pg_textsearch is absent
    - checksum tamper detection, bad names, duplicate versions
    - rollback of a failed migration
    - the one-active-file rule, CHECK violations, cascade deletes and
      full-text search
    - vector dimension equals the configured 384, nearest-neighbour search
      works, and a wrong-dimension vector is rejected
  - **Settings:** defaults, overrides, nine validation failures, the URL
    never appearing in `repr`, and `.env.example` documenting every
    variable read.
  - **Not tested:** migration 0003 and HNSW iterative scans. They need the
    Docker image (pg_textsearch, pgvector 0.8.7), which can't run without
    WSL 2.
- **Outcome:** A tested storage layer and configuration, ready for M1.

---

## 2026-11-18 — `feat(eval): add retrieval metrics and model-selection benchmark`

- **Problem:** Choosing an embedding model and a reranker from vendor tables,
  third-party aggregators or MTEB averages would ignore the two constraints
  that dominate this project: this corpus and this CPU-only laptop. The
  aggregators consulted also disagreed with each other. Decisions needed
  measurements, and selection rules that could not be bent after seeing
  the numbers.
- **Implementation:**
  - **`rag_papers.evaluation.metrics`:** recall@k, reciprocal rank, `rrf()`
    (deterministic tie-breaks) and `summarize()`. These are pure, tested,
    and reused by the later evaluation harness.
  - **`scripts/benchmark_retrieval.py`:**
    - **Silver evaluation with verified labels:** each paper's arXiv
      registry title and abstract are queries; the relevant document is that
      paper.
    - **Indexed text:** page 1 (the printed abstract) and the bibliography
      are removed. Chunks are 250-word windows, at most 6 per paper.
    - **Stages:** `bm25` (bm25s + English stemmer); `dense`
      (sentence-transformers on CPU, float32, `trust_remote_code=False`,
      each model's query prompt) plus a BM25+dense RRF hybrid; `rerank`
      (cross-encoders on the top 30 of the selected hybrid, over a
      deterministic every-k-th query subset).
  - **`scripts/report_retrieval_benchmark.py`:** applies the selection
    rules, fetches licences from the HuggingFace API, records the exact
    cached revision, and writes `docs/experiments/RETRIEVAL_BENCHMARK.md` +
    `retrieval_benchmark.json`.
  - **`pyproject.toml`:** new `retrieval-eval` extra (sentence-transformers,
    bm25s, PyStemmer).
- **Selection rules fixed BEFORE the results were seen (script docstring):**
  - **Embedding:** best hybrid mean MRR@10. Disqualify if the estimated
    corpus embedding time exceeds 3 h or the query encode exceeds 300 ms.
    Within 0.005, prefer the smaller model.
  - **Reranker:** core only with an MRR@10 gain of at least 0.01 and median
    latency of at most 1.5 s.
- **Results (from the generated report):**
  - **BM25 is the strongest single retriever:** mean MRR@10 0.939.
  - **Hybrids:** bge-small 0.915, bge-base 0.916, Qwen3-0.6B 0.938. Qwen3's
    hybrid is the only one to beat BM25 on title queries (0.905 vs 0.891).
  - **Embedding selected: `BAAI/bge-small-en-v1.5`.** It ties bge-base
    within 0.005 at 2.4× the speed: 6.47 vs 2.69 chunks/s, an estimated
    0.56 h vs 1.35 h for the corpus, and 37 vs 92 ms per query.
  - **Qwen3-Embedding-0.6B** has the best quality but is ineligible:
    0.37 chunks/s (≈ 9.8 h) and 608 ms per query.
  - **Rerankers:** both *lowered* MRR on the 53+53-query subset (base 0.916):
    MiniLM-L6 scored 0.796 at 2.2 s/query, bge-reranker-base 0.623 at
    13.3 s/query. **No reranker is core.**
- **Experimental issues found and fixed during the run (recorded so the
  numbers can be trusted):**
  1. **Stalled downloads.** HuggingFace's Xet transfer stalled at about
     0.5 KB/s; plain HTTPS ran at about 1–2 MB/s. Downloads now use
     `HF_HUB_DISABLE_XET=1`.
  2. **Wrong thread hypothesis.** I first assumed slow embedding was caused
     by thread over-subscription on the hybrid P/E-core CPU. Measuring
     22/16/8/6/4 threads gave 4.6–9.1 chunks/s, best at 22, which disproved
     it. The real cost is ≈ 2 × params × tokens FLOPs on a laptop CPU.
  3. **bfloat16 weights.** Qwen3 loads bfloat16 weights by default, which
     ran far slower on this CPU (a run went more than 2 h without
     finishing). All models are now loaded in float32 explicitly, and only
     Qwen3 was re-run.
  4. **Corpus size reduced.** The benchmark corpus was cut from 12 to 6
     chunks per paper, for every model alike, so the 0.6B model could
     finish.
  5. **Reranker base.** The rerank base is passed explicitly (`--base`) as
     the *selected* model's hybrid, which is what production would rerank.
- **Interpretation / caveats:**
  - Silver labels are lexical by construction and favour BM25. The
    reranker quality drop partly reflects 150-word abstract queries being
    out of distribution for MS-MARCO-style cross-encoders.
  - **Latency is decisive regardless:** CPU cross-encoders are too slow
    for an interactive path here.
  - Gold-set gates at M4 decide hybrid-vs-BM25 and any reranker.
- **Alternatives considered:**
  - MTEB leaderboard scores: a different domain and hardware.
  - Hosted embedding/rerank APIs: no account, and a second vendor.
  - Larger local models: memory and speed.
  - Hand-labelled queries now: deferred to M4. The silver set gives
    verified labels at zero labelling cost.
- **Files affected:** `src/rag_papers/evaluation/__init__.py`,
  `src/rag_papers/evaluation/metrics.py`, `scripts/benchmark_retrieval.py`,
  `scripts/report_retrieval_benchmark.py`, `tests/test_eval_metrics.py`,
  `tests/test_benchmark_selection.py`,
  `docs/experiments/RETRIEVAL_BENCHMARK.md`,
  `docs/experiments/retrieval_benchmark.json`, `pyproject.toml`,
  `CODE_UNDERSTANDING.md`, `Decisions.md`.
- **Tests performed:**
  - `tests/test_eval_metrics.py` (3): recall, reciprocal rank, RRF fusion
    and determinism, summarise.
  - `tests/test_benchmark_selection.py` (5): best-eligible selection,
    disqualification on embedding time and on query latency, tie → smaller
    model, reranker gain and latency rules.
  - Full suite: 117 passed. Ruff check and format: clean.
  - The benchmark itself ran to completion for all 3 embedding models and
    2 rerankers.
- **Outcome:** Model choices backed by reproducible measurements on the
  target hardware. Reranking was demoted from core to experiment; the
  hybrid default is provisional.

---

## 2026-11-18 — `docs(architecture): document phase 2 architecture, technology decisions and roadmap`

- **Problem:** Phase 2 must deliver a complete, justified architecture.
  That means a system design covering 21 components, a technology record
  for each major choice, data models, interfaces, an API, frontend,
  evaluation, security and deployment design, a classification of
  advanced-RAG techniques, and an implementation roadmap. Every part must
  be grounded in the Phase 1 dataset findings and the Phase 2 measurements.
- **Implementation:**
  - **`ARCHITECTURE.md` rewritten:**
    - **Environment (§1):** CPU-only, 15.5 GB RAM, Docker blocked by
      missing WSL, HuggingFace Xet stall.
    - **Requirements (§2):** DR-1…DR-14, unchanged from Phase 1.
    - **Overview (§3):** Mermaid flow and ASCII diagrams, plus a
      responsibility table for all 21 requested components with planned
      owner module and milestone.
    - **Stack (§4).**
    - **Decision records (§5),** each with purpose, reasons, alternatives,
      trade-offs, limits, tests and replacement triggers: backend,
      orchestration, parsing, metadata, embeddings, pgvector, BM25, LLM,
      reranker, frontend, evaluation.
    - **Design sections (§6–§15):** ingestion, storage with ER diagram,
      retrieval, the technique classification, generation and citations
      via Claude `search_result` blocks, conversations, API, frontend,
      evaluation, security, logging, monitoring and deployment.
    - **Interfaces (§16):** typed Protocols.
    - **Limitations (§17).**
    - **Roadmap (§18):** M0–M8 with dependencies, deliverables, acceptance
      criteria and risks.
  - **`PROJECT_STATE.md`:** Phase 2 complete, environment findings, the
    owner-visible trade-offs, blockers and the exact Phase 3 handoff.
  - **`README.md`:** status, the selected stack, and the DB and benchmark
    commands.
- **Key decisions recorded (evidence in ARCHITECTURE.md §5):**
  1. **No RAG framework.** A custom typed pipeline, because the quality
     gates, version-aware citations and per-stage traces are
     project-specific.
  2. **Parsing.** PyMuPDF plain text with a per-page gate and pypdf
     fallback; tables via `find_tables` on caption pages only. Docling
     stays a table experiment because it costs too much CPU and drops
     equations. AGPL implications are noted.
  3. **Retrieval.** pgvector (mandated) with HNSW, plus pg_textsearch BM25
     in the same Postgres, falling back to built-in full-text search.
  4. **Embeddings.** bge-small by the pre-registered rule. Qwen3-0.6B is
     the documented replacement candidate.
  5. **Hybrid and reranking.** Hybrid is provisional, behind a gold-set
     gate; reranking is an experiment.
  6. **Generation.** Claude Opus 5.5 (`claude-opus-5-5`, the default
     model) with `search_result` blocks and native citations, verified
     deterministically on every answer.
     - Effort is set explicitly; refusal fallbacks are enabled for this
       attack-heavy corpus.
     - Answers stay free text, because JSON-only output suppresses
       citations.
     - Cost is estimated at about $0.048 per answer, an arithmetic
       estimate rather than a measurement.
     - A cheaper model is left to the owner as configuration.
  7. **Security.** The model is given no tools; retrieved text is data
     only; the database is bound to loopback; there are no secrets in
     settings.
- **Claims removed or corrected during review before commit:**
  - An unverified claim that arctic-embed v2 requires `trust_remote_code`
    was removed.
  - "Hybrid complements BM25" was changed to "provisional", because the
    measurements didn't support it.
  - "ts_rank_cd lacks IDF saturation" was made precise: it uses no
    corpus statistics at all.
  - The Qwen3 throughput was updated from a 32-chunk spot check
    (0.44/s, ≈ 8 h) to the full-run figure (0.37/s, ≈ 9.8 h).
- **Alternatives considered:** per-section, within each record in §5.
- **Files affected:** `ARCHITECTURE.md`, `PROJECT_STATE.md`, `README.md`,
  `CODE_UNDERSTANDING.md`, `Decisions.md`.
- **Tests performed:**
  - Full suite: 117 passed. `ruff check` and `ruff format --check`:
    clean. Note that ruff formats Python code blocks inside Markdown in
    this version; it reflowed the §16 interface block without changing
    its content.
  - `docker compose config` passes.
  - Manual review of every quantitative claim in ARCHITECTURE.md against
    `docs/experiments/RETRIEVAL_BENCHMARK.md` and
    `docs/DATASET_PROFILE.md`.
- **Outcome:** Phase 2 complete. Next is Phase 3: M0 (environment, needs
  WSL 2) and M1 (extraction and metadata load).

---

## 2026-11-18 — `feat(db): add ingestion tracking, block provenance and metadata provenance schema`

- **Problem:** Phase 3 requires several things the Phase 2 schema didn't
  cover:
  - processing status for **every** discovered file, including failed,
    unsupported and duplicate ones
  - raw extracted text kept separate from normalised text
  - provenance from each chunk back to its source content
  - metadata provenance, with manual corrections
  - recorded warnings and failures
  - reprocessing when the parser or chunker version changes

  Docker still cannot run (no WSL), so the pipeline also needs a persistent
  development database.
- **Implementation:**
  - **Migration `0004_ingestion_pipeline.sql`:**
    - **`source_files`:** a status machine, `duplicate_of`, attempts and
      last error.
    - **`documents.title`/`authors` made nullable:** a paper without a
      registry record keeps NULL rather than an invented value.
    - **`document_files`:** gains `parser_version`, `chunker_version`,
      `config_hash`, `processed_at` and `warning_count`.
    - **`pages`:** gains `raw_text`, `clean_text`, `page_class` and
      `image_coverage`.
    - **`blocks`:** layout blocks in reading order, with raw and normalised
      text, bbox, extractor, type and section.
    - **`chunks`:** gains `block_start`/`block_end` and `chunker_version`,
      and the chunk-type set is extended.
    - **`document_metadata`:** keyed by paper, field and source, with a
      `document_metadata_resolved` priority view.
    - **`ingestion_warnings`.**
  - **`rag_papers.db.connection`:** accepts `pgserver:<dir>` URLs (a
    persistent local PG 16 + pgvector 0.6.2) as well as `postgresql://`.
    `load_service_settings()` and `migrate` accept both.
- **Why:**
  - **Blocks as the provenance unit.** A chunk references a contiguous
    block range, and each block has page, bbox, extractor, raw text and
    normalised text. Every chunk can be traced to exact source text and
    position, and to how it was cleaned.
  - **Metadata as provenance rows** rather than overwritten columns. Each
    value records its source and confidence, and manual corrections win
    without destroying the extracted values.
  - **pgserver as the dev database:** the same SQL as production, minus
    pg_textsearch, which Phase 3 doesn't use.
- **Alternatives considered:**
  - JSON files per paper: no transactional idempotency, and harder to
    query across the corpus.
  - A key-value metadata table without a source column: loses provenance.
  - SQLite for development: different SQL dialect, and no pgvector.
- **Files affected:** `db/migrations/0004_ingestion_pipeline.sql`,
  `src/rag_papers/db/connection.py`, `src/rag_papers/db/migrate.py`,
  `src/rag_papers/config.py`, `tests/test_db_schema.py`,
  `tests/test_config.py`, `CODE_UNDERSTANDING.md`, `Decisions.md`.
- **Tests performed:** 29 passed in `test_db_schema.py` and
  `test_config.py`.
  - The new 0004 test covers the source-file status constraint, block
    insert, a NULL-title document, metadata priority (manual over registry
    over PDF text, then registry once the manual row is deleted) and
    rejection of an unknown metadata field.
  - The migration idempotency test now derives expected versions from the
    files rather than hard-coding them.
- **Outcome:** Schema ready for the ingestion pipeline.

---

## 2026-11-18 — `feat(ingest): add document discovery and versioned ingestion configuration`

- **Problem:** Ingestion must discover documents without assuming the count
  (212) or the format, record unsupported and corrupted files instead of
  skipping them, give each document a stable identifier, detect exact
  duplicates, and know when an already-processed file needs reprocessing.
- **Implementation:**
  - **`ingest/discover.py`:** a recursive, sorted, read-only walk.
    - File type comes from magic bytes; the extension isn't trusted.
    - Every file gets a SHA-256.
    - The stable document ID is the arXiv ID from the directory name, else
      from the file name. A file without one gets status `no_identifier`,
      with the reason recorded.
    - Exact duplicates point to the canonical (first-sorted) path.
  - **`ingest/config.py`:** `IngestConfig` with defaults, an optional TOML
    file and overrides; unknown keys are errors.
    - Version tags `PARSER_VERSION+parser_hash` and
      `CHUNKER_VERSION+chunker_hash` are stored per file; a mismatch
      triggers reprocessing.
    - Runtime-only settings (workers, batch size, attempts) are excluded
      from the hashes, so changing them never forces reprocessing.
  - **`ingest/models.py`:** stage dataclasses.
- **Why:**
  - **arXiv ID as the document key:** it is stable across file versions,
    is already the `documents` primary key, and every file in this corpus
    resolves to one (verified: 212/212).
  - **Content hashing:** the SHA-256 keys file versions, so an unchanged
    file is recognised regardless of its path.
  - **Recording files without an identifier:** they are reported with
    status `no_identifier` rather than given a made-up ID, because an
    invented identifier would break the "never guess metadata" rule.
- **Limitation:** a non-arXiv document collection would need an
  identifier scheme (e.g. DOI or a content hash) plus a schema change to
  `documents.arxiv_id`. Out of scope for this corpus; recorded here.
- **Files affected:** `src/rag_papers/ingest/__init__.py`, `config.py`,
  `models.py`, `discover.py`, `tests/test_ingest_discover_config.py`,
  `CODE_UNDERSTANDING.md`, `Decisions.md`.
- **Tests performed:**
  - **Unit tests (5):** ID resolution; statuses for a valid file, an exact
    duplicate, an ID from the file name, a missing ID, a `.pdf` file with
    non-PDF bytes, a `.docx`, an empty file and skipped OS files; discovery
    is deterministic and leaves every file's bytes and mtime unchanged;
    config hashing behaviour; TOML loading and validation.
  - **Real dataset:** 212 files, all `discovered`, 212 distinct IDs.
- **Outcome:** Discovery and configuration ready for extraction.

---

## 2026-11-18 — `feat(ingest): add gated extraction, selective OCR, tables, block classification, normalisation and section structuring`

- **Problem:** Turn each PDF into clean, structured, traceable text. That
  means preserving pages, reading order, paragraphs, headings, tables,
  captions, equations, references and footnotes, without silently
  discarding anything (DR-1…DR-8).
- **Implementation:** `ingest/extract.py`, `classify.py`, `normalize.py`
  and `structure.py`, as described in CODE_UNDERSTANDING.md. Each was
  tested on synthetic PDFs, then on six representative real papers, then
  dry-run over all 212 papers (212/212, 0 errors) before the database
  pipeline was built.
- **Deviations from the Phase 2 architecture (new evidence):**
  1. **Selective OCR is added; Phase 2's DR-4 said "no OCR".** RapidOCR on
     2209.10652 p33 recovered 53 lines of figure annotation (confidence
     0.99) from a page with **zero** text-layer characters. OCR applies
     only to pages with a near-empty text layer and ≥ 10% image coverage;
     the corpus has exactly 3 such pages. It is still no document-level
     OCR.
  2. **The image-coverage threshold is 10%, not Phase 1's 50%.** The
     measured figure pages have 38% and 45% coverage, so a 50% threshold
     would have skipped them.
  3. **Equations stay inline.** Display equations are appended to the
     preceding paragraph rather than becoming separate chunks. This
     resolves a contradiction in ARCHITECTURE.md (§6 vs §8.1) in favour of
     keeping formulas next to the prose that defines their symbols.
- **Problems found by testing and fixed before commit:**
  1. **Table-caption regex anchored to the page.** It is anchored with `^`
     but was applied to whole-page text, so no tables were detected at
     all. It is now matched per line.
  2. **Missing spaces in table cells.** `find_tables` cell text dropped
     inter-word spaces (`bindingtarget`). Cells are now read word-aware.
     Per-cell `get_textbox` cost 0.23 s per call (170 of 240 s on
     2512.01166); a single `get_text("words")` pass per page reduces that
     to 54 s.
  3. **Gate skipped short pages.** The gate applied only to pages with at
     least 200 characters, so a short page whose structured text vanished
     passed silently. It now applies to every page with a text layer.
  4. **MuPDF warning flood.** 345 per-page warnings for 2412.04984 are now
     aggregated per document, with occurrence counts and pages.
  5. **Header detection in short documents.** Repeating-header detection
     required at least 4 pages. The ≥ 3-page / ≥ 30% rule already
     protects short documents, so that guard was removed.
  6. **Structuring failures on real papers, all fixed:**
     - Outlines omit "References", so bibliographies went untyped →
       canonical-heading pass.
     - 2412.04984 matched only 10 of 59 outline entries because its
       fallback pages bury headings inside blocks → 40/59 after splitting
       fallback blocks at outline titles.
     - IEEE roman/italic headings were not recognised → added roman,
       letter and all-caps numbering schemes, with italic as a style
       signal.
     - "I." as a lettered subsection was read as roman numeral I → roman
       now requires all caps.
     - An inline "Abstract—" never ended the front-matter skip → it now
       does.
     - Large-font formulas ("h = ReLU(Wx)") and figure labels became
       headings → alphabetic and math-symbol filters.
     - A stray page-number block merged into a Word-report heading → the
       number merge now requires the same baseline.
     - Ligatures broke heading matching → NFC plus the ligature map.
  7. **De-hyphenation of compounds.** Comparing only the last fragments
     turned `state-of-` + `the-art` into `state-ofthe-art`. Whole tokens
     are now compared, and an existing compound keeps its hyphen.
  8. **`canonical` heading source rejected.** The schema's
     `heading_source` constraint did not allow `canonical`. New migration
     `0005` adds it; committed migrations are never edited.
- **Alternatives considered:**
  - NFKC normalisation: rejected, because it destroys math notation.
  - `find_tables(use_layout=False)`: measured 1–9 tables versus 9–33 with
    layout gating (DPO 1 vs 9; International AI Safety Report 2 vs 18).
    Layout gating is kept for quality.
  - Docling for tables: still too slow on CPU, so it remains the
    documented follow-up for borderless-table row segmentation.
- **Known limitations (recorded, not hidden):**
  - **Borderless-table rows can mis-segment.** Continuation lines merge
    into the next row. All words are present, and `linear_text` is kept.
  - **Outline matching is incomplete for 19 papers** (< 80% of entries
    matched). Unmatched headings fold into their neighbouring section.
  - **Degraded text on 3 pages of 2412.04984:** after pypdf fallback the
    text still shows broken word spacing (`degraded_text`).
- **Files affected:** `src/rag_papers/ingest/extract.py`, `classify.py`,
  `normalize.py`, `structure.py`, `models.py`, `config.py`,
  `discover.py` (duplicate policy), `db/migrations/0005_…sql`,
  `tests/test_ingest_processing.py`,
  `tests/test_ingest_discover_config.py`, `CODE_UNDERSTANDING.md`,
  `Decisions.md`.
- **Tests performed:**
  - **Synthetic tests (12):** character normalisation preserving math;
    five de-hyphenation cases; numbering schemes; the full stage chain
    (margins, table with cell text, captions, outline and canonical
    headings, references and appendix typing, provenance); heuristic
    headings without an outline; the forced gate failure → fallback with
    no text lost; an image-only page → OCR recovers its text, and with OCR
    disabled an `unreadable_page` warning; a corrupted PDF →
    `ExtractionError`.
  - **Discovery:** a duplicate without an identifier points to the
    identified copy.
  - **Full suite:** 147 passed. Ruff clean.
- **Outcome:** Processing stages verified on the whole corpus in a dry
  run: 212/212 papers, 66 fallback pages, 3 OCR pages, headings from the
  outline for 152 papers and the heuristic for 60.

---

## 2026-11-18 — `feat(ingest): add provenance-tracked metadata extraction and structure-aware parent-child chunking`

- **Problem:** Two needs in this stage:
  - **Metadata:** title, authors, year, DOI, abstract, keywords, venue,
    publisher, domain, type and filename, recording where each value
    came from, never inventing missing values, and supporting manual
    correction.
  - **Chunking:** chunks justified by paper structure rather than
    character counts, traceable to source text and pages, and within the
    embedding model's 512-token limit.
- **Implementation:** `ingest/metadata.py` and `ingest/chunk.py`, as
  described in CODE_UNDERSTANDING.md. Defaults: target 300 tokens, max
  400, 1 sentence of overlap, parents up to 1,500. The defaults are
  checked by the chunking experiment commit.
- **Why:**
  - **Metadata:** the registry is authoritative for arXiv IDs. PDF-derived
    values are still recorded with lower confidence, so they can be
    compared and used where the registry has gaps (keywords, the ingested
    version). Publisher is left missing: no source here states it, and
    mapping DOI prefixes to publishers would be a guess.
  - **Chunking units:**
    - A paragraph is the smallest academic unit, so chunks never cut one
      unless it alone exceeds `max_tokens`.
    - Tables and captions stay atomic because table and figure questions
      target them.
    - Equations stay with the prose that defines their symbols.
    - Parent chunks give the LLM section-level context (ARCHITECTURE.md
      §8.1).
  - **Token counting** uses the embedding model's own tokenizer, so the
    limit is exact rather than estimated.
- **Problems found by testing and fixed before commit:**
  1. **Chunks over the limit.** The full-corpus dry run produced 241
     chunks over `max_tokens` (up to 1,723). Word windows sized from a
     whole-sentence token ratio underestimate math and code. `pack_words`
     now packs by exact per-word counts, guaranteed by a final check and
     an oversized-table-row fallback.
  2. **Abbreviation guards misplaced.** The sentence splitter's
     abbreviation lookbehinds were at the wrong position ("e.g." split
     mid-sentence); each guard now includes the final period.
  3. **Closure over loop variables.** The `flush` closure captured loop
     variables (ruff B023); it now takes explicit arguments.
- **Alternatives considered:**
  - Fixed-size character windows (the Phase 2 benchmark's method): cut
    paragraphs, tables and equations arbitrarily.
  - Semantic chunking via sentence-embedding similarity: needs an
    embedding per sentence (bge-small runs at about 6.5 chunks/s on this
    CPU, so roughly hours for the corpus's sentences) and adds little
    where explicit structure already marks topic boundaries. Deferred.
  - Single-level chunking: loses section context for generation.
- **Files affected:** `src/rag_papers/ingest/metadata.py`,
  `src/rag_papers/ingest/chunk.py`, `tests/test_ingest_metadata_chunk.py`,
  `CODE_UNDERSTANDING.md`, `Decisions.md`.
- **Tests performed:** `tests/test_ingest_metadata_chunk.py` (9 tests):
  - registry, PDF and derived values each carry their own source
  - one value per field and source, matching the primary key
  - publisher is never guessed
  - without a registry record, authors stay missing
  - the registry cache is used and offline mode makes no network call
  - abbreviation-aware sentence splitting
  - chunks never cross sections; pages and block ranges match their
    source blocks; every source block's text appears in its chunk;
    margins are never chunked; the table chunk keeps its caption
  - long paragraphs split with 1 sentence of overlap
  - `pack_words` stays within the limit and loses no characters
  - a math-dense single "sentence" yields 0 chunks over the limit
  - chunking is deterministic

  Full suite: 147 passed.
- **Outcome:** Metadata and chunking ready for storage.

---

## 2026-11-18 — `feat(ingest): add incremental, checkpointed ingestion runner with storage, reports and CLI`

- **Problem:** Phase 3 requires the pipeline itself to be reliable:
  - batch and incremental processing
  - retries, error tracking and a failed-document report
  - checkpoints, so a crash loses little
  - idempotency, so an unchanged paper never creates duplicate chunks
  - reprocessing when parser or chunker versions change
  - configurable settings, a management CLI, inspection tools and
    reports
- **Implementation:** `ingest/store.py`, `pipeline.py`, `report.py` and
  `__main__.py`, as described in CODE_UNDERSTANDING.md. One transaction
  per document is the checkpoint unit. Reprocessing replaces derived rows
  by file SHA, and version tags (code version + config hash) decide
  `unchanged` versus reprocess.
- **Why:**
  - **Per-document transactions:** a crash loses at most the document in
    flight, with no half-written documents.
  - **Delete-and-replace keyed by content hash:** this is the simplest
    correct idempotency. Chunk IDs change on reprocessing, but that is
    acceptable before embeddings exist. Phase 4 may key embeddings by
    `content_sha256` so they can be reused.
  - **Retries:** only failure classes that can succeed on retry are
    retried (worker exceptions, DB connection errors). Corrupt or
    encrypted PDFs fail fast.
  - **Manual metadata survives reprocessing,** because rows with source
    `manual` are never deleted.
- **Problems found by the end-to-end test and fixed before commit:**
  1. **`canonical` heading source rejected by the schema** (fixed via
     migration 0005, in the earlier commit).
  2. **Identifier-less duplicates mislabelled.** A byte-identical copy
     without an arXiv ID was labelled `no_identifier` instead of
     `duplicate`. It now points to the identified canonical copy (in the
     earlier commit).
- **Performance finding:** PyMuPDF's table finder runs a neural layout
  model (ONNX) whose sessions default to one thread per physical core.
  Under 8 worker processes that oversubscribes the CPU: one paper took
  249 s in the pool versus 34 s alone. Worker initialisers now cap the
  ONNX threads at `cpu_count ÷ workers`. This is implemented in the
  extraction commit and wired in here.
- **Alternatives considered:**
  - A task queue (Celery, RQ): a broker to operate for a single-machine
    batch job.
  - Per-stage persistence of intermediates: more complex; a full
    re-extract of the corpus takes minutes.
  - An upsert-by-ordinal chunk merge: complex, with no benefit before
    embeddings exist.
- **Files affected:** `src/rag_papers/ingest/store.py`, `pipeline.py`,
  `report.py`, `__main__.py`, `tests/test_ingest_pipeline.py`,
  `pyproject.toml` (S608 exemption for constant SQL fragments in
  report.py), `CODE_UNDERSTANDING.md`, `Decisions.md`.
- **Tests performed:** `tests/test_ingest_pipeline.py` runs end to end
  against real PostgreSQL 16 (pgserver) on a synthetic dataset of 7
  files: a structured paper; an exact duplicate; a corrupted PDF; a
  `.docx`; an identifier-less duplicate; and an image-page paper with no
  registry record. It checks:
  - exact statuses for all six source files
  - `ExtractionError` recorded for the corrupt file
  - chunk provenance against the stored blocks (pages, section, text)
  - OCR text stored, and an `ocr_text` chunk
  - title left NULL without a registry record, the `registry_missing`
    warning, and no resolved authors
  - **a second identical run: 2 unchanged, row counts identical**
  - manual metadata survives a reprocess forced by a chunker config
    change, with all chunks carrying the new chunker version
  - a modified file creates a new active version while the old row is
    kept, inactive
  - the report renders
  - every original file's SHA-256 and mtime are unchanged (except the
    file the test edits on purpose)

  Full suite: 147 passed. Ruff clean.
- **Outcome:** A production-style ingestion runner, ready for the full
  corpus run.

---

## 2026-11-18 — `perf(ingest): choose chunk size and overlap from a measured experiment`

- **Problem:** The task asks for chunk sizes and overlaps to be tested on
  a representative subset rather than fixed by assumption.
- **Implementation:** `scripts/chunking_experiment.py`. It runs the real
  extraction → classification → normalisation → structuring chain once on
  20 representative papers (math-heavy, table-heavy, two-column,
  glyph-fragmented, Word, HTML print, OCR pages, typical LaTeX), then
  chunks with 6 configurations: target/max 200/280, 300/400 and 400/480
  tokens, each with overlap 0 or 1 sentence.
- **Selection rule (fixed in the docstring before running):**
  1. Zero chunks may exceed the 512-token model limit with the planned
     `title › section path` prefix.
  2. Title MRR must be within 0.01 of the best.
  3. Among the rest, take the lowest share of split-paragraph chunks.
  4. Ties go to the mean closest to about 330 tokens.
- **Results (docs/experiments/CHUNKING_EXPERIMENT.md):**
  - **400/480 is excluded:** one chunk would exceed the limit with its
    prefix.
  - **300/400 vs 200/280:** 300/400 splits fewer paragraphs (6.4% of
    chunks vs 11.2%) and scores higher on BM25 title MRR@10 (1.0 vs
    0.95).
  - **Overlap:** adding 1 sentence of overlap slightly raises the
    split-piece share (6.8% vs 6.4%), because the repeated sentence
    pushes some pieces over the target.
  - **Chosen: target 300 / max 400 / overlap 0.** The
    `overlap_sentences` default changes from 1 to 0 (this changes the
    chunker hash before the first full run).
- **Caveat:** the silver title→paper MRR saturates at 1.0 on a 20-paper
  index, so it only rules out degraded configurations. It cannot rank
  the good ones. Overlap's possible benefit for answer generation (split
  paragraphs keeping a bridging sentence) is not measurable without the
  M4 gold set; parent chunks already provide the surrounding context.
  Revisit at M4.
- **Alternatives considered:** larger chunks (fewer splits, but they
  violate the model limit with the prefix); smaller chunks (more cut
  paragraphs and slightly lower retrieval).
- **Files affected:** `scripts/chunking_experiment.py`,
  `docs/experiments/CHUNKING_EXPERIMENT.md`,
  `src/rag_papers/ingest/config.py`, `CODE_UNDERSTANDING.md`,
  `Decisions.md`.
- **Tests performed:**
  - The experiment ran to completion on all 20 papers × 6 configurations.
  - The config tests still pass; the overlap behaviour itself is tested
    with an explicit `overlap_sentences=1` config.
- **Outcome:** Chunking defaults are backed by measurement.

## 2026-11-18 — `fix(ingest): classify near-margin page numbers and record partially included blocks`

- **Context:** a corpus-wide provenance audit of the first full run
  (28,016 child chunks) found two defects:
  1. **Page numbers missed.** Bare page numbers in 57 papers sit at
     8–12% of the page height, just outside the 8% margin zone. They
     were kept as paragraph or reference blocks (360 bottom, 154 top,
     48 in reference lists) and ended up in chunk text ("… 22").
  2. **Unrecorded partial blocks.** 193 chunks listed a source block
     whose full text was not in the chunk. The cause was a split piece
     packed together with other units: `split_part` was only recorded
     for single-unit chunks.
- **Decision:**
  - Bare page numbers (`PAGE_NUMBER` pattern only) are now margins
    within a 12% zone (`PAGE_NUMBER_ZONE`). Running-header detection
    keeps its 8% zone, so ordinary short text near the edge is not
    affected.
  - Every chunk that contains a split piece records
    `metadata.partial_blocks`, the ordinals of blocks only partly
    included.
  - `PARSER_VERSION` and `CHUNKER_VERSION` are bumped to 1.0.1, so the
    next run reprocesses every document.
- **Alternatives considered:** requiring the number to repeat across
  pages. This was rejected because one-page or alternating layouts
  would still leak numbers. The bare-number pattern is narrow enough on
  its own.
- **Files affected:** `src/rag_papers/ingest/classify.py`,
  `src/rag_papers/ingest/chunk.py`, `src/rag_papers/ingest/config.py`,
  `tests/test_ingest_processing.py`,
  `tests/test_ingest_metadata_chunk.py`, `Decisions.md`.
- **Tests performed:**
  - A new test for page numbers at 9–10% and 89–91% of the height
    (plus a mid-page number that must stay a paragraph).
  - The split-paragraph test now asserts that every block whose text is
    not wholly in a chunk is listed in `partial_blocks`.
  - Full suite: 148 passed.
- **Outcome:** both audit defects are fixed in code. A corpus re-run and
  re-audit follow.

## 2026-11-18 — `fix(ingest): make per-document checkpoints durable and keep workers busy`

- **Context:**
  - **Checkpoints were not durable.** During the second full run the
    ingestion connection was "idle in transaction" for over 50 minutes.
    `file_state()` issued a plain read on a non-autocommit connection,
    which opened an implicit transaction. Every later
    `conn.transaction()` (one per document) became a SAVEPOINT inside
    it, so nothing was committed until the run ended. A crash would have
    lost every document. The earlier claim of a checkpointed runner was
    therefore wrong until this fix. The first full runs only succeeded
    because they finished cleanly.
  - **Idle workers.** Per-batch `pool.map` waited for a batch's slowest
    file. Sampling showed 1 of 8 workers busy for long stretches.
  - **Hidden progress.** `print` to a redirected file was
    block-buffered, so progress was invisible.
  - **Provenance gap.** The re-audit after the 1.0.1 fix left one
    issue: the small-tail merge rebuilt the previous chunk from its text
    and dropped its `partial_blocks`.
- **Decision:**
  - `run_ingestion` commits any open transaction and switches the
    connection to autocommit, so each `store_document` transaction
    commits on its own.
  - Files are submitted from a bounded window of 2 × workers in-flight
    futures (`wait(FIRST_COMPLETED)`), with a checkpoint line every
    `batch_size` files.
  - The CLI logs with `flush=True`.
  - The merge keeps `partial_blocks` and `equations`, and
    `CHUNKER_VERSION` becomes 1.0.2.
  - Added `scripts/audit_chunk_provenance.py`, the read-only audit used
    to find these issues.
- **Alternatives considered:**
  - Committing explicitly after each read. This is fragile: any new
    read reintroduces the bug.
  - Requiring callers to pass an autocommit connection. That moves the
    footgun to every caller.
- **Files affected:** `src/rag_papers/ingest/pipeline.py`,
  `src/rag_papers/ingest/__main__.py`, `src/rag_papers/ingest/chunk.py`,
  `src/rag_papers/ingest/config.py`, `scripts/audit_chunk_provenance.py`,
  `tests/test_ingest_pipeline.py`,
  `tests/test_ingest_metadata_chunk.py`, `CODE_UNDERSTANDING.md`,
  `Decisions.md`.
- **Tests performed:**
  - `test_interrupted_run_keeps_completed_documents`: a simulated kill
    while storing the second document leaves the first committed, as
    seen from another connection; the next run resumes. It fails on the
    old runner (0 documents kept).
  - `test_small_tail_merge_keeps_partial_blocks` fails without the
    chunk fix.
  - Full suite: 150 passed.
- **Outcome:** checkpoints are durable and resumable. A full corpus
  re-run follows for chunker 1.0.2.

## 2026-11-18 — `docs(ingest): add the verified full-corpus ingestion report`

- **Context:** the Phase 3 deliverable needs the processing statistics,
  produced from the database rather than written by hand.
- **Decision:**
  - Commit `docs/ingestion/INGESTION_REPORT.md` and
    `ingestion_summary.json`, both generated by
    `python -m rag_papers.ingest report` after run 4.
    - Run 4: parser 1.0.1, chunker 1.0.2; 212 processed, 0 failed.
    - Run 5: idempotency check; 212 unchanged in 1.5 s, all row counts
      identical.
  - Fix the table renderer:
    - `|` inside a cell is now escaped. The "Parser | chunker
      versions" row had broken the table.
    - The status rows are labelled as the latest run's file status.
- **Verification behind the numbers:**
  - `scripts/audit_chunk_provenance.py` passes on all 28,000 child
    chunks.
    - Two bare page numbers remain, inside an OCR text block
      (2512.18311 p90) and a detected table cell (2610.01365 p7). These
      are reported as known limitations.
  - All 212 dataset files have identical SHA-256, size and mtime before
    and after runs 3–5.
- **Files affected:** `src/rag_papers/ingest/report.py`,
  `docs/ingestion/INGESTION_REPORT.md`,
  `docs/ingestion/ingestion_summary.json`, `Decisions.md`.
- **Tests performed:** the end-to-end pipeline tests (which render the
  report) pass; ruff is clean.
- **Outcome:** the Phase 3 statistics are reproducible from one command.

## 2026-11-18 — `fix(ingest): detect checklist headings the outline omits as template sections`

- **Context:** M2's acceptance criterion requires the NeurIPS checklist
  to be tagged in the 4 papers Phase 1 found. A check against the stored
  data showed only 1 of the 4 (2506.21584) tagged `template`.
  - In 2610.00969, 2506.07736 and 2406.13352 the checklist heading
    ("NeurIPS Paper Checklist", "Checklist") is a bold standalone block
    that the PDF outline does not list.
  - Their checklists were therefore typed as `appendix` or
    `references`.
- **Decision:** the canonical-heading pass also accepts standalone
  styled blocks (6 words or fewer) that match `TEMPLATE_HEADING`.
  `PARSER_VERSION` is bumped to 1.0.2.
- **Alternatives considered:** content-based tagging on the checklist's
  first question. This was rejected because the heading gives the exact
  section start, and the question text is template-specific.
- **Files affected:** `src/rag_papers/ingest/structure.py`,
  `src/rag_papers/ingest/config.py`,
  `tests/test_ingest_processing.py`, `CODE_UNDERSTANDING.md`,
  `Decisions.md`.
- **Tests performed:**
  - A new synthetic test: a checklist heading missing from the outline
    starts a template section. It fails without the fix.
  - Full suite: 151 passed.
  - Reprocessing the 4 papers gives `template` sections in all 4.
- **Outcome:** the M2 checklist criterion is met. A full corpus re-run
  follows.

## 2026-11-18 — `docs: record phase 3 completion, refreshed report and phase 4 handoff`

- **Context:** Phase 3 has ended. The docs still described Phase 2 and
  planned rather than implemented ingestion.
- **Decision:**
  - Regenerate the ingestion report after run 7, with parser and
    chunker at 1.0.2.
  - **PROJECT_STATE.md:** record the phase status, verified results,
    weak spots, limitations, commits, resume steps and the Phase 4
    handoff.
  - **ARCHITECTURE.md:** add §6.1 with the implemented design and its
    deviations from the plan. The deviations are:
    - `dict` blocks are the primary extraction;
    - selective OCR at 10% image coverage;
    - NFC instead of NFKC normalisation;
    - equations stay inline;
    - a 12% zone for page numbers;
    - extra tables;
    - measured chunk sizes;
    - pgserver as the development database.
    M1 and M2 are marked done.
  - **README:** the status and ingestion commands.
- **Verification behind the docs:**
  - Run 7: 208 processed plus 4 unchanged = 212, 0 failed.
  - Run 8: 212 unchanged, with identical row counts.
  - The provenance audit passes on all 28,000 child chunks.
  - The dataset is byte-identical before and after.
  - 5 template sections: the 4 known NeurIPS checklists plus the
    AISTATS checklist in 2502.05163, checked by reading it.
- **Files affected:** `README.md`, `PROJECT_STATE.md`,
  `ARCHITECTURE.md`, `docs/ingestion/*`, `Decisions.md`.
- **Tests performed:** documentation only. Full suite: 151 passed.
- **Outcome:** Phase 3 is complete. Phase 4 starts from the handoff in
  PROJECT_STATE.md.

## 2026-11-18 — `feat(db): add versioned embedding sets, content-addressed vector cache and embedding run tracking`

- **Context:** Phase 4 needs embeddings that cannot mix models or
  dimensions, survive Phase 3 reprocessing, and can be rebuilt next to a
  live index. 0002's `chunk_embeddings` used a free-text `model_id`,
  a fixed `vector(384)` column and one global HNSW index:
  - nothing tied a vector to a model configuration;
  - a second model with other dimensions needed a new table;
  - reprocessing a paper regenerates chunk ids (delete-then-insert),
    which would cascade away every vector of that paper and force
    re-embedding.
- **Decision:** migration 0006.
  - **`embedding_sets`:** an immutable configuration identified by
    `config_hash`, with status building → ready → active → retired and
    at most one active set.
  - **`chunk_embeddings`:**
    - an untyped `vector` column with `CHECK (vector_dims = dimensions)`
      and a composite FK `(set, dimensions)`;
    - provenance columns: `file_sha256` (document version), chunker
      version, content hash, input hash and input tokens.
  - **`embedding_cache`:** keyed by `(set, sha256 of the exact model
    input)`.
  - **`embedding_runs` / `embedding_failures`.**
  - **HNSW indexes:** partial per set, created after the set is
    complete. They are expression indexes over `embedding::vector(dims)`,
    the pgvector-documented pattern for mixed dimensions.
  - **Legacy table:** 0006 drops the 0002 table only if it is empty,
    and raises otherwise. It had 0 rows.
- **Alternatives considered:**
  - A table per model. This needs DDL per model and makes mixing
    possible by mistake.
  - Vectors only in a content-addressed table joined to chunks. That
    gives ANN over vectors that may belong to no current chunk, with
    post-filtering losses.
  - Stable chunk ids across reprocessing. This would need Phase 3
    storage changes; the cache gives the same benefit without touching
    Phase 3.
- **Files affected:** `db/migrations/0006_embedding_versioning.sql`,
  `tests/test_db_schema.py`, `src/rag_papers/config.py`,
  `CODE_UNDERSTANDING.md`, `ARCHITECTURE.md`, `Decisions.md`.
- **Tests performed** (real PostgreSQL via pgserver, not mocked):
  - wrong-length vectors and wrong-dimension rows are rejected;
  - two sets with different dimensions coexist;
  - a second active set is rejected;
  - deleting a chunk cascades its embeddings;
  - a partial HNSW expression index answers a cosine query;
  - 0006 refuses to drop a non-empty 0002 table.
  - Schema tests: 8 passed.
- **Outcome:** the storage contract for Phase 4 indexing is in place.

## 2026-11-19 — `feat(index): add verified local embedder and incremental, resumable embedding indexer with storage validation`

- **Context:** Phase 4 needs embedding generation that is reproducible,
  idempotent, resumable and safe against model mixing, plus validation
  utilities. The Phase 2 model (bge-small-en-v1.5) was re-verified first.
  - **From the cached revision `5c38ec7c405e…`:** BERT, 384-d, 512
    positions, CLS pooling, a Normalize module, a lower-cased tokenizer.
  - **From the model card:** MIT licence; normalised vectors compared
    by cosine / dot product; a query-only instruction prefix with no
    instruction for passages; only the relative order of scores is
    meaningful.
  - **Measured on this laptop (battery, 1.4 GHz):**
    - throughput: batch 16 gives 16 chunks/s, batch 32–64 gives 10–12
      chunks/s, and length sorting helps;
    - query encoding: 16 ms;
    - memory: about 830 MB RSS;
    - real inputs are 252 tokens at p50, 446 at max, and 0 are over
      512.
  - **Cost and rate limits:** none (local model, no API).
- **Decision:** `rag_papers.index` (see CODE_UNDERSTANDING.md):
  - an `Embedder` protocol, with a verified sentence-transformers
    implementation;
  - an identity hash over the vector-defining settings;
  - chunk and vector validation before anything is stored;
  - restore from the content-addressed cache before embedding;
  - length-sorted batches of 16, with one transaction per batch as the
    checkpoint;
  - per-input isolation of failures, retries and backoff;
  - HNSW build and set validation after a complete run;
  - gated activation, and explicit, dry-run-first pruning.
  - Over-long inputs are recorded as failures, never truncated
    silently.
  - New `index` optional dependency group.
- **Alternatives considered:**
  - Embedding inside the Phase 3 workers. This couples two version
    axes, and re-embedding would require reparsing.
  - Truncating to 512 tokens. That silently loses text; none of the
    current inputs needs it.
  - An ONNX or OpenVINO runtime. Not needed: throughput gives about
    30–45 minutes for the corpus.
- **Files affected:** `src/rag_papers/index/*`, `tests/test_index.py`,
  `pyproject.toml`, `CODE_UNDERSTANDING.md`, `Decisions.md`.
- **Tests performed:**
  - 16 tests in `tests/test_index.py`: unit tests, real-PostgreSQL
    integration tests with a fake embedder, and one real-model test.
  - Full suite: 168 passed.
  - Fixed while testing: per-test database names now use a UUID.
    `hash(object())` repeated, so tests collided and hung.
- **Outcome:** the embedding service is ready for the corpus run.

## 2026-11-19 — `fix(index): embed identical inputs once and tolerate cached inputs on store`

- **Context:** the first full-corpus run stopped after 656 vectors with a
  `UniqueViolation` on `embedding_cache`.
  - Phase 3 produced 59 groups of identical child chunks (143 chunks)
    with the same title, section path and text. Examples: a repeated
    running title in 2412.04984, and "(Continued on next page)" in
    2603.02588.
  - Identical chunks that fell into different batches produced the same
    cache key; the cache `COPY` only de-duplicated within one batch.
  - The run was marked `failed`, and the 656 committed vectors were
    intact.
- **Decision:**
  - Group pending chunks by input hash, embed each distinct input once,
    and attach its vector to every chunk sharing it. The count is
    reported as `duplicate_inputs`.
  - The cache insert uses `INSERT … ON CONFLICT DO NOTHING`, which is
    safe against concurrent or earlier runs.
  - The duplicate chunks are kept, since Phase 3 owns chunk content.
    They are noted as a limitation for retrieval (Phase 5 may collapse
    identical results).
- **Files affected:** `src/rag_papers/index/indexer.py`,
  `tests/test_index.py`, `Decisions.md`.
- **Tests performed:**
  - `test_identical_inputs_across_batches_are_embedded_once`: 6
    identical chunks span batches of 4. It reproduces the
    `UniqueViolation` on the previous code and passes now.
  - `tests/test_index.py`: 17 passed.
- **Outcome:** the corpus run can resume from its 656 committed vectors.

## 2026-11-19 — `fix(index): make a no-op embedding run succeed with the real tokenizer`

- **Context:** the first idempotency re-run on the real corpus was
  recorded as `failed` with `IndexError`. Nothing was written or
  changed; the row fingerprint was identical.
  - The Hugging Face tokenizer raises on an empty batch.
  - The fake embedder used in tests returned `[]`, so the idempotency
    test passed on the fake but failed on the real model.
- **Decision:**
  - `SentenceTransformerEmbedder.count_tokens([])` returns `[]`, and the
    indexer skips counting when there is no work.
  - The fake embedder now raises on an empty batch, like the real one.
  - The idempotency test asserts the no-op run's status is `succeeded`.
- **Files affected:** `src/rag_papers/index/embedder.py`,
  `src/rag_papers/index/indexer.py`, `tests/test_index.py`,
  `Decisions.md`.
- **Tests performed:**
  - The tightened test fails on the previous indexer and passes now.
  - The real-model test covers `count_tokens([])`.
  - `tests/test_index.py`: 17 passed.
  - Real corpus re-run: 0 candidates, `succeeded` in 0.4 s, exit 0,
    with an identical fingerprint over chunk ids, input hashes and
    vector values.
- **Outcome:** idempotent re-runs are verified with the real model.

## 2026-11-19 — `perf(index): measure the vector index and choose ef_search from real queries`

- **Context:** Step 5 requires the index parameters to be justified, not
  arbitrary. Step 8 requires measured throughput, insert time, search
  latency, memory and index build time. Run on the real corpus (set 1,
  28,000 vectors).
- **Results** (docs/experiments/VECTOR_INDEX_BENCHMARK.md):
  - **Index:** HNSW `m = 16`, `ef_construction = 64`; built in 7.2 s;
    57 MB.
  - **Recall on 20 real questions:** `ef_search` 40 gives recall@10
    0.94; 100 gives 0.995; 200 gives 1.0. All take 6–8 ms at p50,
    against 63 ms for exact search.
  - **Recall on 300 stored vectors as queries:** 0.990 at ef 40, 0.999
    at ef 100.
  - **Type filters** (pgvector 0.6 post-filters): ef 40 returns 9.9 of
    10 rows, with recall 0.91. ef ≥ 100 returns all 10, with recall 1.0.
  - **Per-paper filter through the `chunks` join:** 150–210 ms. Filtering
    on the indexed `chunk_embeddings.file_sha256` takes 1.1 ms (exact).
  - **Throughput:**
    - embedding: 10.5 chunks/s (batch 16 beats 32);
    - inserts: 311 rows/s;
    - query encoding: 78 ms at p50; end-to-end about 85 ms.
  - **Memory:** 813 MB RSS at peak.
- **Decision:**
  - Keep the pgvector default build parameters; the recall above shows
    no need to change them.
  - Set `EmbeddingConfig.hnsw_ef_search = 200`, which Phase 5 applies
    per query. It gives the best recall for less than 1 ms extra and
    keeps k rows under post-filtering.
  - Recommend per-paper search via `file_sha256`.
  - No extra concurrency: one process already saturates the PyTorch
    threads.
- **Alternatives considered:**
  - `ef_search = 40` (the default): recall 0.94 on real questions,
    below the 0.98 target.
  - Larger `m` / `ef_construction`: not needed at recall 1.0, and they
    would slow the build.
  - Exact search only: 63–290 ms, acceptable at this scale but with no
    headroom.
- **Caveat:** 20 real questions is a small sample; the 300
  stored-vector queries corroborate it. Timings were taken at a
  1.4 GHz clock.
- **Files affected:** `scripts/benchmark_vector_store.py`,
  `docs/experiments/VECTOR_INDEX_BENCHMARK.md`,
  `docs/experiments/vector_index_benchmark.json`,
  `src/rag_papers/index/config.py`, `pyproject.toml`, `Decisions.md`.
- **Tests performed:** the benchmark ran to completion; ruff is clean.
- **Outcome:** the index configuration is backed by measurement.

## 2026-11-19 — `docs: record phase 4 completion, verified index statistics and phase 5 handoff`

- **Context:** Phase 4 has ended. The docs described embeddings as
  planned rather than implemented.
- **Decision:**
  - **PROJECT_STATE.md:** the phase status, verified embedding and index
    statistics, commits, limitations, resume steps and the Phase 5
    handoff (the exact dense-search SQL, the per-paper path, joins for
    citations, default exclusions).
  - **ARCHITECTURE.md:** a new §5.6.1 describing the implemented design
    and its deviations: versioned sets, partial per-set HNSW, the cache,
    `ef_search = 200`, per-paper search via `file_sha256`, and 28,000
    chunks instead of the estimated 10–20k. M3's dense part is marked
    done.
  - **README:** the status and index commands.
- **Verification behind the docs:**
  - `python -m rag_papers.index verify` passes every check on set 1
    (active): 28,000 of 28,000 embedded, 0 failed, 0 missing.
  - The Phase 3 provenance audit still passes.
  - The idempotent re-run, the resume after interruption and the cache
    restore after reprocessing were all measured on the real corpus.
  - Full suite: 169 passed.
- **Files affected:** `PROJECT_STATE.md`, `ARCHITECTURE.md`,
  `README.md`, `Decisions.md`.
- **Outcome:** Phase 4 is complete. Phase 5 starts from the handoff in
  PROJECT_STATE.md.

## 2026-11-20 — `feat(retrieval): add modular hybrid retrieval engine with filters, fusion, dedupe and context expansion`

- **Context:** Phase 5 needs a retrieval engine that does the following:
  - uses the Phase 4 embeddings and pgvector index;
  - finds exact technical terms;
  - applies metadata filters correctly;
  - fuses retrievers without adding incomparable scores;
  - preserves provenance;
  - is inspectable stage by stage.

  It must use the Phase 2 interfaces (Retriever, Fuser, Reranker, ContextBuilder) and no
  framework.
- **Decision:** `rag_papers.retrieval`, with one module per stage (see CODE_UNDERSTANDING.md).
  - **Keyword retrieval:** BM25 via `bm25s` over a research-aware tokenizer, as
    application-side BM25, a documented ARCHITECTURE §5.7 alternative.
    - pg_textsearch (the planned BM25) needs the production image, which can't run
      without WSL.
    - Built-in FTS has no IDF, and is kept as a measured comparison.
    - The BM25 index is cached and fingerprinted against the chunk table, so it can't
      drift from Postgres.
  - **Filters:** resolved once into allowed active files plus a chunk SQL predicate.
    - Both retrievers apply the same plan.
    - Sparse metadata fields report coverage instead of silently excluding papers.
  - **Dense search under filters:** exact for selective filters (≤ 25 files). HNSW with
    `ef_search = max(200, k)` otherwise, re-run exactly when post-filtering returns fewer
    than k rows.
  - **Fusion:** RRF by rank (default `k = 60`). Normalised-score fusion is available for
    the evaluation; raw cosine and BM25 scores are never added.
  - **Dedupe:** identical texts are collapsed (59 boilerplate groups found in Phase 4).
  - **Context expansion:** within the same section only, under a token budget.
  - **Query parsing:** an author or ID is applied only when it matches the corpus;
    caller-supplied filters win.
  - Defaults for the open choices (stemming, title in the BM25 text, fusion, per-paper
    cap, reranking, query enhancement) are set by the evaluation that follows, not
    assumed.
- **Alternatives considered:**
  - LangChain / LlamaIndex retrievers: rejected in Phase 2 (§5.2).
  - FTS as the only lexical retriever: no IDF; measured next.
  - Score addition (dense + BM25): different, uncalibrated scales.
  - Whole-parent context by default: up to 1,500 tokens per hit; neighbours are tighter.
- **Files affected:** `src/rag_papers/retrieval/*`, `tests/test_retrieval.py`,
  `pyproject.toml` (S608 exemption for the filter compiler), `CODE_UNDERSTANDING.md`,
  `Decisions.md`.
- **Tests performed:**
  - 26 tests in `tests/test_retrieval.py`: unit tests, real-PostgreSQL integration tests
    with a bag-of-words embedder, and one real-model test.
  - **Smoke run on the real corpus:**
    - "greedy coordinate gradient" puts the GCG paper first;
    - "papers by Hubinger" parses to a 5-paper filter and uses the exact search path;
    - an off-topic query's top dense similarity is 0.57, against 0.74–0.94 for in-scope
      questions.
- **Outcome:** a working engine. Quality evaluation and the default settings follow.

## 2026-11-21 — `feat(eval): evaluate retrieval configurations and set evidence-based retrieval defaults`

- **Context:** The engine's open choices needed evidence rather than assumptions:
  - stemming;
  - title in the BM25 text;
  - fusion method and weights;
  - per-paper cap;
  - chunk-type exclusions;
  - query enhancement;
  - reranking;
  - the insufficient-evidence threshold.

  Phase 2's silver set (titles and abstracts) only tests paper lookup, so it can't judge
  conceptual or multi-paper questions.
- **Decision:**
  - **Dev set:** `eval/retrieval/dev_v1.jsonl`, 90 questions in 12 categories. Relevance
    comes from checkable evidence, recorded per question:
    - phrase occurrence in SQL;
    - registry metadata;
    - title-based paper sets chosen by the assistant;
    - phrase absence for out-of-scope questions.
  - **Harness:** `scripts/evaluate_retrieval.py`, which also re-runs the 424-query silver
    set. Results are in `docs/experiments/RETRIEVAL_EVALUATION.md`.
  - **Defaults adopted:**

    | Setting | Default | Evidence |
    |---|---|---|
    | Retrievers | hybrid dense + BM25, RRF `k = 60`, equal weights | Dev MRR@10: hybrid 0.951 vs dense 0.918 vs BM25 0.921. RRF `k = 20`, weights 2:1 either way, and normalised fusion are all within ±0.002: no reason to tune. |
    | BM25 | stemming on; title and section path indexed | Dev MRR: no stemming 0.883; no title 0.807, silver title MRR 0.869. |
    | Appendices | kept; references and templates still excluded | Dev MRR 0.951 → 0.959. Paraphrase MRR 0.889 → 1.0. Silver title MRR loses 1 query (1.0 → 0.995). Deviates from ARCHITECTURE §8.1, which assumed appendices were noise. |
    | Per-paper cap | 2 | Dev recall@10 0.759 → 0.869 at equal MRR. Conceptual recall rises 0.39 → 0.69, filtered 0.65 → 0.92. |
    | Dedupe | on | No measured quality change; it prevents duplicate boilerplate. |
    | Acronym expansion, decomposition, rerank | off, available | See below. |
    | Insufficient evidence | flagged when top dense similarity < 0.62 **and** lexical coverage < 0.8 | The only grid point with no in-scope false flags: 2/4 out-of-scope, 0/86 in-scope, 0/424 silver. |

    - **Acronym expansion** lowers dev MRR (0.951 → 0.932); comparison MRR drops from
      0.58 to 0.42.
    - **Decomposition** leaves dev MRR at 0.950.
    - **Rerankers** fail the pre-registered rule (gain ≥ 0.01 MRR and ≤ 1.5 s):
      - MiniLM: 0.912 at 1.3 s;
      - bge-reranker-base: 0.883 at 10.7 s.
- **Alternatives considered:**
  - FTS as the lexical retriever: dev MRR 0.638 and silver 0.596. On 150-word queries
    it takes about 36 s.
  - A cap of 3: recall 0.834.
  - Routing short term queries to BM25: BM25 alone gets exact-phrase hit@1 0.87 vs
    hybrid 0.73. Not adopted, because it would be tuned on the same 15 questions.
  - Hybrid + cap 2 + BM25×2: silver +0.004, dev recall −0.013, within noise. Not
    adopted, to avoid a tuned weight.
- **Files affected:**
  - `src/rag_papers/retrieval/{config,dense,pipeline}.py`:
    - the defaults;
    - `bm25_include_title`;
    - a bounded query-embedding memo.
  - `src/rag_papers/evaluation/retrieval_eval.py`, `scripts/evaluate_retrieval.py`,
    `eval/retrieval/dev_v1.jsonl`.
  - `docs/experiments/RETRIEVAL_EVALUATION.md` and its JSON.
  - `tests/test_retrieval.py`: new default exclusions and a default-cap test.
- **Tests performed:**
  - 27 retrieval tests pass.
  - Full evaluation on both sets for 22 configurations (rerankers on dev only).
  - Full-pipeline latency with the defaults, including encoding and neighbour context:
    p50 39 ms, p95 88 ms.
- **Outcome / limitations:**
  - Defaults are evidence-based on this corpus. The cap trades exact-phrase P@5
    (0.57 → 0.44) for paper diversity; set `max_per_paper=None` for phrase lookups.
  - Dev relevance sets are not human-labelled and may be incomplete.
  - Only 4 out-of-scope questions exist, so the insufficient-evidence flag is weak.

## 2026-11-21 — `docs: record phase 5 completion, retrieval results and phase 6 handoff`

- **Context:** Phase 5 ends. The architecture, state and README documents had to reflect
  what was built and measured, and Phase 6 needed an exact interface to build on.
- **Decision:**
  - ARCHITECTURE §8.3 records the implementation and its deviations from §8.1–§8.2:
    - application-side BM25;
    - appendices kept;
    - per-paper cap 2 in place of the 3-parents rule;
    - interface signatures.
  - §9 records each technique's measured status; roadmap row M4 is marked done.
  - PROJECT_STATE records the verified results, limitations and the Phase 6 handoff.
  - The README gains a retrieval section.
  - A `retrieval` extra (bm25s, PyStemmer, sentence-transformers, numpy) is added, so
    the runtime no longer depends on the Phase 2 `retrieval-eval` experiment extra.
  - The CLI documents `--max-per-paper 0` (no cap).
- **Alternatives considered:** reusing `retrieval-eval` as the runtime extra. Rejected,
  because it is named and documented as experiment-only.
- **Files affected:** `ARCHITECTURE.md`, `PROJECT_STATE.md`, `README.md`,
  `Decisions.md`, `pyproject.toml`, `src/rag_papers/retrieval/{__main__,config}.py`
  (comments and help only).
- **Tests performed:**
  - The full suite: 196 passed.
  - ruff check and format are clean; the repo hygiene check is OK.
  - `pip install -e ".[retrieval]"` works.
  - The README search command works on the real corpus: GCG question, 72 ms, full
    provenance.
- **Outcome:** Phase 5 is complete; Phase 6 (generation) is blocked only on Anthropic
  credentials.

## 2026-11-21 — `feat(generation): add evidence construction, grounded prompting, Claude client and citation validation`

- **Context:** Phase 6 needs answers grounded in the retrieved passages, with citations
  that map to stored records and are checked rather than trusted. No Anthropic
  credentials are configured on this machine.
- **Decision:**
  - **Native citations** (ARCHITECTURE §10): every evidence unit is sent as a
    `search_result` block with citations enabled.
    - Its `source` is a stable id (`arxiv:<id>v<version>#chunk=<id>`).
    - Its content is one text block per passage, so citations point at real block
      ranges.
    - The model never writes citation metadata; it comes from our records.
  - **Free-text answers, structured by code:** citations can't be combined with
    `output_config.format` (the API returns a 400), so the answer follows a line
    contract (`Status:`, sentence markers, `Uncertainty:`) that is parsed and validated.
  - **Pages from parser blocks:** `chunks.metadata.block_ordinals` → `blocks.page_number`
    gives a passage's page. Otherwise the chunk's range is used, labelled
    `page_precision = "chunk"`. Pages never come from chunk indexes.
  - **Two-level validation:**
    - deterministic structural checks against the evidence sent and the database;
    - a lexical support heuristic per claim, with number checks.

    Invalid citations are dropped and reported. A citation alone never makes a claim
    "supported".
  - **Claude client:**
    - `messages.stream(...).get_final_message()` with `output_config.effort`;
    - no `thinking` or sampling parameters (Opus 5.5 rejects them);
    - server-side refusal fallbacks on (ARCHITECTURE §5.8), retried once without them
      if rejected;
    - typed `LLMError` kinds.
  - **`ExtractiveLLM`:** an offline stand-in, so the whole pipeline runs and is tested
    without credentials. It is labelled and never reported as answer quality.
- **Alternatives considered:**
  - JSON structured output with model-written citation ids: rejected. It can't use
    native citations, and the ids would be model-generated, so fabrication would have
    to be caught afterwards.
  - Per-chunk search results without paragraph splitting: rejected. Citations would
    cover whole chunks, too coarse for claim checking.
  - Mocking the SDK: kept to SDK-shaped dicts in `convert_message` tests; no
    network-level mock.
- **Files affected:** `src/rag_papers/generation/{__init__,evidence,prompts,llm,answer,validate,schema}.py`,
  `tests/test_generation.py`, `pyproject.toml` (the `generation` and `api` extras),
  `CODE_UNDERSTANDING.md`, `Decisions.md`.
- **Tests performed:** 7 tests in `tests/test_generation.py`, and 34 tests together with
  the retrieval suite.
  - **Unit:** message assembly and roles, SDK-response conversion including refusals,
    parsing of claim kinds and format errors.
  - **Integration against pgserver:**
    - reference and source ids, with pages checked against the database (block and
      chunk precision);
    - redundancy removal and the token budget;
    - validation of a real citation;
    - rejection of fabricated index, range, source and quotation;
    - flagging of a number the cited passage doesn't contain;
    - the offline stand-in, end to end.
- **Outcome:** the generation core works on real data without a model. No real-Claude
  answer has been produced, so answer and citation quality are unmeasured.

## 2026-11-21 — `feat(generation): add research-task orchestration, conversations and answer storage`

- **Context:** the generation core needed one flow from question to validated answer;
  research capabilities (summary, comparison, limitations, gaps and others); follow-up
  questions that don't contaminate retrieval; and server-side conversation state.
- **Decision:**
  - **One orchestrator** (`ResearchAssistant.ask`) for every capability.
    - Capabilities differ only in the task instruction and retrieval plan, so no
      endpoint duplicates retrieval or generation logic.
    - Plans run several retrieval calls (per paper or per aspect) and merge them
      round-robin, so every named paper or aspect gets evidence.
  - **Abstention:** when nothing is retrieved, the answer is `insufficient` and the LLM
    isn't called.
  - **Ungrounded answers are downgraded:** an answer the model marks `answered` but that
    carries no valid citation is reported as `insufficient`.
  - **Provider failures** return status `error` with the retrieved evidence. They never
    return a fabricated answer.
  - **Follow-ups (ARCHITECTURE §11):** only questions detected as dependent are
    rewritten; retrieval uses the standalone question. The rewrite is validated, with a
    deterministic fallback. Generation answers the original question with the last 6
    turns as plain text.
  - **Migration 0007:** adds the task, standalone question, status and full structured
    answer to `messages`, and `source_id` to `answer_citations`. The 0001 tables are
    reused.
- **Alternatives considered:**
  - Always rewriting follow-ups: wastes a call, and can import unrelated history.
  - Retrieving with the concatenated history: contaminates retrieval (the prompt
    forbids it).
  - Separate pipelines per capability: duplicated logic.
  - Multi-query and HyDE: not added. They need an LLM call per query, and the Phase 5
    retrieval evaluation showed no recall gap that would justify them.
- **Files affected:** `src/rag_papers/generation/{tasks,conversation,orchestrator}.py`,
  `db/migrations/0007_answers.sql`, `tests/test_generation.py`, `CODE_UNDERSTANDING.md`,
  `Decisions.md`.
- **Tests performed:** 14 generation tests. The 7 new ones are integration tests on
  pgserver:
  - end to end with the offline LLM, with citations and pages checked against `chunks`;
  - persistence of messages, citations and traces;
  - task plans: summary confined to its paper, comparison covering both papers,
    synthesis breadth, limitation sections;
  - the no-evidence and off-topic paths;
  - timeout, refusal, uncited and fabricated-citation answers;
  - a missing status line, and no LLM at all;
  - 7 input-validation cases;
  - follow-ups: independent, rewritten, and failed rewrite falling back to the heuristic,
    with plain-text history;
  - injected instructions staying inside `search_result` content.
- **Outcome:** the flow works end to end with scripted and offline models. Real-Claude
  answers are still untested, because there are no credentials.

## 2026-11-21 — `feat(api): add the research RAG HTTP API, generation evaluation and weak-evidence abstention`

- **Context:** the backend needed an HTTP interface (ARCHITECTURE §12) and a check of the
  whole pipeline on the real corpus. The first real-corpus run showed out-of-scope
  questions reaching the generator whenever passages matched them only weakly: 0/4 were
  answered as insufficient by the pipeline itself.
- **Decision:**
  - **FastAPI app** with the §12 routes plus ask, summary, compare and message-citation
    endpoints.
    - Each one calls the same orchestrator.
    - Strict request models; RFC 9457 errors with a code.
    - Health reports LLM readiness.
    - One connection per process behind a lock.
    - No body logging.
  - **Weak-evidence abstention:** if every retrieval call is flagged insufficient, the
    answer is `insufficient` and the LLM isn't called; the evidence is still returned.
    The Phase 5 calibration flagged 0/86 in-scope dev questions and 2/4 out-of-scope.
    It can be switched off (`abstain_on_weak_retrieval`).
  - **Offline stand-in changes:** it no longer pretends to rewrite follow-ups (it raises
    `unavailable`, so the deterministic fallback runs). For questions with no content
    terms, it cites the leading passages.
  - **Generation evaluation:** 29 real-corpus questions, with an independent database
    re-check of every shown citation. The Claude run is gated on credentials and an
    explicit cost flag.
  - **SSE streaming is deferred.** Streamed citation deltas can't be tested without
    credentials, and the requirement allows streaming only where it is reliable. Answers
    are returned whole.
- **Alternatives considered:**
  - Letting the model decide on weakly matched evidence: kept as the configurable
    fallback, but unmeasured without Claude.
  - Async endpoints with a connection pool: unnecessary for a single-user, CPU-bound
    service, and the pgserver dev database is one process.
- **Files affected:** `src/rag_papers/api/{__init__,app,models}.py`,
  `src/rag_papers/generation/{orchestrator,llm}.py`, `scripts/evaluate_generation.py`,
  `eval/generation/questions_v1.jsonl`,
  `docs/experiments/{GENERATION_EVALUATION.md,generation_evaluation.json}`,
  `tests/test_generation.py`, `CODE_UNDERSTANDING.md`, `Decisions.md`.
- **Tests performed:** 18 generation tests (3 API, 1 abstention).
  - The API tests cover health; ask in a conversation; history; stored citations; chunk
    inspection matching citations; summary, compare, search with a year filter;
    documents; and 10 error cases with problem JSON.
  - **Real corpus, offline stand-in:**
    - 73/73 shown citations passed the validator and the independent database re-check;
    - the relevant paper was retrieved for 22/22 questions and cited for 21/22;
    - 2/4 out-of-scope questions abstained deterministically;
    - p50 151 ms end to end.
  - **Production wiring smoke test (`create_app()` on the real database):** without
    credentials, health is `degraded` and answers return `error` with evidence; in
    offline mode answers carry block-precise citations.
- **Outcome:** the backend pipeline is functional and tested structurally. Real-Claude
  answer quality, citation behaviour and refusal rates remain unmeasured until
  credentials are provided.

## 2026-11-21 — `docs: record phase 6 completion, generation results and phase 7 handoff`

- **Context:** Phase 6 ends. Its documents had to record what was built, what was
  verified, and what wasn't: there has been no live Claude run.
- **Decision:**
  - ARCHITECTURE gains §10.1 (generation as implemented), plus implementation notes in
    §11 and §12. Roadmap rows M5 and M6 are marked built, with their caveats.
  - PROJECT_STATE records the verified real-corpus figures, labelled as pipeline
    measures and not answer quality, the limitations, and the Phase 7 handoff.
  - The README gains generation and API commands.
  - `.env.example` documents `RAG_LLM` and `RAG_LIVE_TESTS`.
  - A live Claude test exists but runs only with credentials and `RAG_LIVE_TESTS=1`, so
    an ordinary test run never spends money.
- **Alternatives considered:** running the live evaluation automatically whenever a key
  appears. Rejected, because it would spend money without explicit approval.
- **Files affected:** `ARCHITECTURE.md`, `PROJECT_STATE.md`, `README.md`, `.env.example`,
  `tests/test_generation.py`, `Decisions.md`.
- **Tests performed:**
  - The full suite: 214 passed, 1 skipped (live).
  - ruff check and format are clean; the repo hygiene check is OK.
- **Outcome:** the backend RAG generation and citation pipeline is complete and tested
  structurally. Answer quality awaits the owner's credentials and approval of a billed
  run.


## 2026-11-29 - LangGraph orchestration and Mr Proffessor rename

- **Context:** the user requested replacing question-answering orchestration with
  LangGraph and naming the project "Mr Proffessor".
- **Decision:** replace the sequential `ask` implementation with a typed `StateGraph`.
  Retain hybrid retrieval, prompts, the Anthropic client, citation validation, conversation
  persistence, API response contracts and existing error/abstention behavior.
- **Routing:** explicit conditional edges handle no evidence, weak retrieval and generation
  failures. A shared finish node records timings and persists the turn once per invocation.
- **Scope:** graph checkpointing, automatic retries and replay are not enabled. This
  supersedes the earlier choice of framework-free question-answering orchestration.
- **Naming:** distribution `mr-proffessor`, API title "Mr Proffessor API"; keep `rag_papers`
  imports and existing database/deployment identifiers to preserve working commands and data.
- **Validation:** 16 graph/API tests passed, covering real graph execution, native citation
  validation, follow-up rewriting, summary plans, early exits, state isolation and saving
  each turn once per invocation. Full suite: 154 passed, 3 environment-dependent failures
  (dataset path, tokenizer and OCR), 6 skipped (including PostgreSQL integration modules
  without `pgserver`). Ruff, changed-file formatting, diff and repository hygiene checks passed.
- **Environment:** used a separate ignored `.venv-langgraph` with Python 3.11 and LangGraph
  1.2.24 because the existing `.venv` points to an unavailable Python installation.
