# Research-Paper RAG

A retrieval-augmented question-answering system over a corpus of about **212
AI-safety research papers**. The goal is precise answers grounded in the
papers, with citations a reader can verify.

> **Status: Phase 1 (dataset intelligence) is complete.** The corpus has been
> profiled with reproducible scripts. See the findings in
> [docs/DATASET_PROFILE.md](docs/DATASET_PROFILE.md) and the resulting
> requirements in [ARCHITECTURE.md](ARCHITECTURE.md). **No RAG functionality
> has been implemented yet.** See [PROJECT_STATE.md](PROJECT_STATE.md).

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

Technology choices for these components are made in Phase 2, from the
Phase 1 requirements. They will be recorded in [Decisions.md](Decisions.md)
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

## Running checks

There is no RAG application to run yet. The quality gates are:

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest
python scripts/check_repo_hygiene.py   # after `git add`; blocks secrets, PDFs, data, large files
```

## Project structure

```
.
├── src/rag_papers/          # Package: config + profiling/ (Phase 1 dataset forensics)
├── scripts/                 # CLIs: profile_dataset, compare_parsers, repo-hygiene checker
├── docs/                    # DATASET_PROFILE.md + dataset/ machine-readable reports (generated)
├── tests/                   # pytest suite
├── data/                    # Git-ignored generated artifacts (only README tracked)
├── pyproject.toml           # Packaging, dependencies, ruff and pytest config
├── .env.example             # Environment variable template (no secrets)
├── README.md                # This file
├── PROJECT_STATE.md         # Current phase, status, and exact resume steps
├── CODE_UNDERSTANDING.md    # Technical explanation of the codebase
├── ARCHITECTURE.md          # Dataset-derived requirements; design TBD (Phase 2)
└── Decisions.md             # Chronological engineering decision log
```

Directories for the backend/API, frontend, evaluation and deployment will be
added by the phases that need them.

## Contributing workflow

- One logical unit per commit, using [Conventional Commits](https://www.conventionalcommits.org/).
- Each commit updates `CODE_UNDERSTANDING.md` and adds a `Decisions.md` entry.
- Run all checks and the hygiene script before committing.
- Never commit `.env`, datasets, generated indexes, or model weights.
