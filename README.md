# Research-Paper RAG

A retrieval-augmented question-answering system over a corpus of about **212
AI-safety research papers**. The goal is precise answers grounded in the
papers, with citations a reader can verify.

> **Status: Phase 0 (foundation) is complete.** The repository, tooling, safety
> checks and documentation exist. **No RAG functionality has been implemented
> yet.** See [PROJECT_STATE.md](PROJECT_STATE.md).

## Expected capabilities (planned, not yet implemented)

| Capability | Status |
|------------|--------|
| Robust ingestion of research-paper PDFs (text, sections, metadata) | Not yet implemented |
| Structure-aware chunking | Not yet implemented |
| Embedding and vector indexing | Not yet implemented |
| Hybrid retrieval and reranking | Not yet implemented |
| Grounded answer generation with paper- and passage-level citations | Not yet implemented |
| Evaluation harness (retrieval and answer quality) | Not yet implemented |
| API and user interface | Not yet implemented |

The technology choices for these components will be made after the dataset
is profiled in Phase 1. They will be recorded in [Decisions.md](Decisions.md)
and [ARCHITECTURE.md](ARCHITECTURE.md).

## Prerequisites

- **Python 3.11** (3.11.x is tested; `<3.13` is enforced in `pyproject.toml`)
- **Git** 2.40 or later
- On Windows, the `py` launcher is used to select Python 3.11

## Setup

```bash
# 1. Create and activate a virtual environment
py -3.11 -m venv .venv            # Windows (python3.11 -m venv .venv elsewhere)
source .venv/Scripts/activate     # Git Bash  |  .venv\Scripts\Activate.ps1 in PowerShell
                                  # macOS/Linux: source .venv/bin/activate

# 2. Install the package with development tools
python -m pip install -e ".[dev]"

# 3. Configure the environment
cp .env.example .env              # then edit .env; never commit it
```

`.env` must set `DATASET_DIR` to the directory that contains the papers. The
expected layout is one sub-directory per arXiv ID, each holding a
`paper.pdf`. The dataset stays outside this repository and is treated as
read-only. See [`.env.example`](.env.example) for every variable.

## Running checks

There is no application to run yet. The quality gates are:

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest
python scripts/check_repo_hygiene.py   # after `git add`; blocks secrets, PDFs, data, large files
```

## Project structure

```
.
├── src/rag_papers/          # Application package (skeleton only)
├── scripts/                 # Developer tooling (repo-hygiene checker)
├── tests/                   # pytest suite
├── data/                    # Git-ignored generated artifacts (only README tracked)
├── pyproject.toml           # Packaging, dependencies, ruff and pytest config
├── .env.example             # Environment variable template (no secrets)
├── README.md                # This file
├── PROJECT_STATE.md         # Current phase, status, and exact resume steps
├── CODE_UNDERSTANDING.md    # Technical explanation of the codebase
├── ARCHITECTURE.md          # Architecture documentation (filled in from Phase 1)
└── Decisions.md             # Chronological engineering decision log
```

Directories for the backend/API, frontend, evaluation and deployment will be
added by the phases that need them.

## Contributing workflow

- One logical unit per commit, using [Conventional Commits](https://www.conventionalcommits.org/).
- Each commit updates `CODE_UNDERSTANDING.md` and adds a `Decisions.md` entry.
- Run all checks and the hygiene script before committing.
- Never commit `.env`, datasets, generated indexes, or model weights.
