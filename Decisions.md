# Engineering Decision Log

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
