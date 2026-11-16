# Project State

Persistent project memory. Read this first when resuming work. It is updated
at every major milestone and at the end of every phase.

_Last updated: 2026-11-16, end of Phase 1._

## Objective

Build a high-quality, advanced RAG system over a corpus of AI-safety research
papers. Answers must be grounded, cited (paper, version, section, page) and
evaluated.

## Current phase

- **Phase 0 (foundation): complete.**
- **Phase 1 (dataset intelligence and forensic analysis): complete.**
- **Next: Phase 2, architecture and technology selection.** This is the
  first phase that may write ingestion code.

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

## Architecture

Requirements DR-1 to DR-14 are in `ARCHITECTURE.md` §2. No technology has
been selected.

## Completed work

- **Phase 0:** repository, `.gitignore` and `.gitattributes`,
  `.env.example`, hygiene checker, docs.
- **Phase 1:**
  - **Config:** `config.py`, a settings loader with read-only dataset
    enforcement.
  - **Profiling package `rag_papers.profiling`:** `inventory`,
    `pdf_profile`, `arxiv_meta`, `duplicates`, `domain`,
    `extraction_eval`, `report` and `report_markdown`.
  - **CLIs:** `scripts/profile_dataset.py` (stages `inventory`, `profile`,
    `arxiv`, `duplicates`, `domain`, `report`, `all`) and
    `scripts/compare_parsers.py`.
  - **Reports:** `docs/DATASET_PROFILE.md` and `docs/dataset/*` (manifest,
    CSVs, summaries).
  - **Requirements:** `ARCHITECTURE.md` updated with the dataset-derived
    requirements.
  - **Tests:** 91 passing, all on synthetic PDFs, plus integrity checks of
    the committed reports against the dataset.

## Key decisions (details in Decisions.md)

1. The dataset is read-only and outside the repo. `load_settings()` refuses
   unsafe paths.
2. Metadata has two layers. The verified layer is the arXiv registry
   (cached and rate-limited; `defusedxml`; certifi-verified TLS). The
   extracted/heuristic layer comes from the PDF and is labelled as such.
3. Parser claims are measured against parser-independent ground truth
   (outline titles, block geometry).
4. Reports are generated, never hand-edited, and contain no full text.
5. Profiling tools are in optional extras (`profiling`, `parser-eval`).
   They are not production choices.

## Git status

- Branch `main`. No remote is configured, and nothing has been pushed.
- Repo-local identity: `Aasthik`.
- Phase 1 commits (oldest first):
  1. `feat(config): add settings loader with dataset path validation`
  2. `feat(profiling): add dataset file inventory with validity and exact-duplicate checks`
  3. `feat(profiling): add per-document PDF profiler for metadata, structure, content and extraction quality`
  4. `feat(profiling): add arXiv registry metadata enrichment`
  5. `style(profiling): place S310 suppression on the arXiv request line`
  6. `feat(profiling): measure structured-extraction text loss per page`
  7. `feat(profiling): add near-duplicate, version, boilerplate and research-domain analysis`
  8. `feat(profiling): add sampled PDF parser comparison harness`
  9. `feat(profiling): generate dataset reports from profiling outputs`
  10. `docs: add dataset profile report and phase 1 findings` (the commit
      that adds this file's current version)
- After commit 10 the working tree is expected to be clean. Always verify
  with `git status`.

## Environment

| Tool | Version / note |
|------|----------------|
| OS | Windows 11 Home; 22 CPU cores, no GPU, 15.5 GB RAM |
| Python | 3.11.9 in `.venv`. Use `py -3.11` or `.venv/Scripts/python`; bare `python` is a Store stub. |
| Key packages | pymupdf 2.1, pymupdf4llm 2.1, pypdf 7.1, scikit-learn 1.9, docling 2.150.1 (+ torch 2.15 CPU), pytest 9.2, ruff 0.17 |
| Network | The arXiv API (`export.arxiv.org`) is reached over TLS with the certifi bundle. Responses are cached in `data/profile/arxiv_raw/`. |
| Console | Set `PYTHONIOENCODING=utf-8` when printing paper text in Git Bash (cp1252 default). |

## Outstanding issues

- **Profiler blind spot:** heading, font and structure statistics come from
  MuPDF `dict` output, so they are blind to 2412.04984's lost pages. Page
  character counts use plain text.
- **Untested Docling options:** Docling formula enrichment and OCR models
  were not evaluated (CPU-only host).
- **Docling timings are contaminated:** concurrent profiling jobs inflated
  the times for 2610.00327 and 2610.01995. They are directional only.
- **Licence:** PyMuPDF is AGPL. This must be considered in Phase 2 if it is
  shipped.
- **No automatic pre-commit hook:** run the checks manually.
- **Unresolved data limits:** publisher and keyword metadata are largely
  unavailable from the sources used; preprint-vs-published status cannot be
  verified for most papers.

## How to resume (exact steps)

```bash
cd C:/Users/aasth/RAG
git status && git log --oneline | head -12     # clean tree; latest commit is the Phase 1 docs commit
.venv/Scripts/python -m pip install -e ".[dev,profiling]"   # add ,parser-eval only if re-running Docling
.venv/Scripts/python -m pytest                  # expect 91 passed
# .env must exist with DATASET_DIR (see the path above); copy from .env.example if missing
.venv/Scripts/python scripts/profile_dataset.py all   # regenerates data/profile + docs (≈5–10 min)
git status                                      # docs/ should be unchanged (deterministic)
```

Read, in order: `PROJECT_STATE.md` → `docs/DATASET_PROFILE.md` →
`ARCHITECTURE.md` §2 → `Decisions.md` → `CODE_UNDERSTANDING.md`.

## Next phase: Phase 2 (architecture and technology selection)

1. Choose, and record in Decisions.md with evidence:
   - **Primary text extractor and fallback (DR-1, DR-2).** Consider pypdf
     vs PyMuPDF, and licensing.
   - **Layout and table strategy (DR-3, DR-6).** Options: pymupdf4llm,
     Docling on table pages only, or a hybrid.
   - **Heading strategy** for the 56 papers without an outline.
2. Choose the embedding model(s), lexical index, vector store and
   generation model against DR-12 and DR-13. Decide local vs hosted, and
   fill in `.env.example`.
3. Define the data model (document, version, section, chunk, table, caption,
   citation) and the chunking policy (DR-7, DR-8, DR-10).
4. Design the evaluation set: retrieval, faithfulness, citation and version
   correctness, table and equation questions, and injection robustness.
5. Write `ARCHITECTURE.md` §3–§10. Implementation of ingestion starts only
   after these decisions.
