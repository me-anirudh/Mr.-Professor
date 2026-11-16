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

Tests use synthetic PDFs built by `tests/conftest.py::make_pdf`. No real
papers are used in tests.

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
| `ARCHITECTURE.md` | Target design. Placeholder until after dataset profiling. |

## 5. Components

| Component | Status |
|-----------|--------|
| Technology stack | Partly decided: Python 3.11 + pip/venv + pytest/ruff. Everything else is decided after dataset profiling |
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
| Testing | Infrastructure only: pytest suite covering the package smoke test, the repo-hygiene checker and `.gitignore` rules |
| Deployment | Not yet implemented |
