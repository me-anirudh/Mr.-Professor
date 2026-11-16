# data/

Local, **git-ignored** workspace for generated artifacts (extracted text,
chunks, embeddings, indexes, evaluation outputs). Only this README is tracked.

- The source dataset is **not** stored here. It lives outside the repository
  and is referenced through `DATASET_DIR` in `.env`. It is treated as
  read-only and untrusted input.
- Everything under `data/` must be reproducible from the source dataset plus
  committed code. Deleting it should never lose information.
- Sub-directory layout will be defined in Phase 1/2 and documented in
  `CODE_UNDERSTANDING.md`.
