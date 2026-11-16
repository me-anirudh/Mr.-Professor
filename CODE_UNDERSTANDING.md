# Code Understanding

Permanent technical explanation of this codebase. It documents **only what
exists**. Anything not built yet is marked **Not yet implemented**. Update it
in the same commit as any change it describes.

_Last updated: 2026-11-16 (Phase 0)._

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

### Data location policy

- **Source dataset:** outside the repo, read-only, untrusted. Its path comes
  from `DATASET_DIR`.
- **Generated artifacts:** `data/` (git-ignored), or `DATA_DIR`.

## 3. Components

| Component | Status |
|-----------|--------|
| Technology stack | Not yet decided (after dataset profiling) |
| Backend / API | Not yet implemented |
| Frontend | Not yet implemented (whether one is needed is undecided) |
| Database / vector store | Not yet implemented |
| Ingestion | Not yet implemented |
| Chunking | Not yet implemented |
| Embeddings | Not yet implemented |
| Retrieval | Not yet implemented |
| Reranking | Not yet implemented |
| Generation | Not yet implemented |
| Citations | Not yet implemented |
| Evaluation | Not yet implemented |
| Testing | Not yet implemented |
| Deployment | Not yet implemented |
