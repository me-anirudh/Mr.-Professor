# Project State

Persistent project memory. Read this first when resuming work. It is updated
at every major milestone and at the end of every phase.

_Last updated: 2026-11-16, end of Phase 0._

## Objective

Build a high-quality, advanced RAG system over a corpus of AI-safety research
papers. Answers must be grounded, cited and evaluated.

## Dataset

| Item | Value |
|------|-------|
| Expected size | About 212 research papers |
| Location (outside repo, read-only) | `C:\Users\aasth\Documents\ai_safety_dataset\ai_safety_dataset\papers` |
| Observed layout (shallow listing only) | 212 sub-directories named by arXiv ID (e.g. `1606.06565`, `2212.08073`), each containing one `paper.pdf` |
| Observed file types | 212 `.pdf` files, nothing else |
| Total size | About 550 MB |
| Profiled? | **No.** Text extractability, scanned pages, page counts, language, metadata quality and duplicates are all unknown. That is Phase 1's job. |

The dataset is referenced via `DATASET_DIR` in `.env`. It must never be
modified, copied into the repo, or committed.

## Current phase

**Phase 0 (Project foundation, Git and documentation) is complete.**
**Next: Phase 1 (dataset profiling).**

## Completed work (Phase 0)

- Git repository initialised on `main`. The identity is set **repo-locally**
  (author name `Aasthik`) at the user's instruction. Global
  Git config was not touched.
- `.gitignore` and `.gitattributes`, with regression tests.
- `.env.example`, containing placeholders only.
- A Python 3.11 package skeleton (`src/rag_papers`) with pytest and ruff.
- `scripts/check_repo_hygiene.py`, a pre-commit gate against secrets, PDFs,
  data and large files.
- Documentation: README, CODE_UNDERSTANDING, Decisions, ARCHITECTURE
  (placeholder) and this file.

## Architecture

Not yet decided. Only the language and tooling are fixed (Python 3.11, pip +
venv, pytest, ruff). See `ARCHITECTURE.md` for the open questions.

## Key decisions so far (details in Decisions.md)

1. The dataset stays outside the repo and is referenced by `DATASET_DIR`.
   `*.pdf` and `data/*` are git-ignored as a backstop.
2. Directory ignore patterns that could clash with source packages are
   root-anchored.
3. Python 3.11, not 3.14, for ML/PDF library wheel availability.
   `requires-python` is capped at `<3.13`.
4. `src/` layout. No runtime dependencies until the dataset has been
   profiled.
5. A stdlib hygiene checker scans the **staged** content before every commit.
6. No speculative directories. Each phase creates what it needs.

## Git status

- Branch: `main`. No remote is configured, and nothing has been pushed.
- Commits (oldest first):
  1. `chore: initialize repository with ignore rules and env template`
  2. `chore: establish project structure and baseline checks`
  3. `docs: add project documentation foundation` (the commit that adds this
     file)
- After commit 3 the working tree is expected to be clean. `.venv/` exists
  locally and is ignored. Always confirm with `git status`.

## Environment

| Tool | Version | Notes |
|------|---------|-------|
| OS | Windows 11 Home | Git Bash and PowerShell are both available |
| Python | 3.11.9 (venv), 3.14.4 also installed | Bare `python`/`python3` are Microsoft Store stubs; use `py -3.11` or `.venv/Scripts/python` |
| pip | 26.x | |
| Git | 2.54.0 | |
| Node / npm | 24.15.0 / 11.12.1 | Unused so far |
| Docker | 29.8.1 | Unused so far |
| Dev deps | pytest 9.2.0, ruff 0.17.5 | |

## Outstanding issues

- No `.env` exists yet. Create it from `.env.example` and set `DATASET_DIR`
  before Phase 1.
- Git identity is repo-local only. Other repos on this machine still have no
  identity.
- The `<3.13` Python cap should be revisited once dependencies are known.
- There is no automatic pre-commit hook. The hygiene script is run manually.
  Wiring it into `.git/hooks/pre-commit` or the `pre-commit` framework is
  optional.

## How to resume (exact steps)

```bash
cd C:/Users/aasth/RAG
git status && git log --oneline           # expect a clean tree and the 3 commits above
py -3.11 -m venv .venv                    # only if .venv is missing
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python -m pytest            # expect all tests to pass
cp .env.example .env                      # then set DATASET_DIR (path above)
```

Then read, in order: `PROJECT_STATE.md` → `Decisions.md` →
`CODE_UNDERSTANDING.md` → `ARCHITECTURE.md`.

## Next phase: Phase 1 (dataset profiling)

Profile the corpus read-only, without building any RAG components:

1. Add a minimal config loader that reads `DATASET_DIR` and `DATA_DIR`, and
   validates that the dataset path exists and is outside the repo.
2. Inventory every file: path, arXiv ID, size, hash, PDF validity and
   encryption. Detect duplicates.
3. Per PDF, record: page count, embedded-text vs scanned ratio, extraction
   quality samples, presence of tables, figures, equations and references,
   metadata (title, authors, year) availability, and language.
4. Write the results to `data/profile/` (git-ignored). Commit only the
   profiling code, tests and a summarised report in `docs/`.
5. Choose and record (in Decisions.md) the PDF parsing approach. Then draft
   `ARCHITECTURE.md` sections 1, 3 and 10 from evidence.
