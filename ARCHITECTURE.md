# Architecture

> **Status: placeholder.** No architecture has been chosen. Decisions will be
> made after the dataset is profiled in Phase 1, recorded in `Decisions.md`,
> and then written up here. Nothing below is a commitment.

## 1. Context and goals

- **Goal:** answer questions over about 212 AI-safety research papers with
  grounded, verifiable citations.
- **Quality attributes to prioritise (to be confirmed):** answer faithfulness,
  citation accuracy, retrieval recall on technical content (equations,
  tables, figures), reproducibility, and local-first operation.
- **Known constraints:**
  - The corpus is PDF-only (`<arxiv-id>/paper.pdf`, 212 files, about
    550 MB).
  - Paper content is untrusted input.
  - The development host runs Windows 11.

## 2. System overview

_To be defined._ This section will hold a component diagram and the
request/data flow.

## 3. Offline pipeline

| Stage | Responsibility | Design | Status |
|-------|----------------|--------|--------|
| Ingestion / parsing | PDF → structured text + metadata | TBD | Not designed |
| Cleaning / normalisation | Fix layout artifacts, references, math | TBD | Not designed |
| Chunking | Structure-aware segments with provenance | TBD | Not designed |
| Embedding | Dense (and possibly sparse) representations | TBD | Not designed |
| Indexing / storage | Vector, lexical and metadata stores | TBD | Not designed |

## 4. Online (query) pipeline

| Stage | Responsibility | Design | Status |
|-------|----------------|--------|--------|
| Query understanding | Rewriting, decomposition, filters | TBD | Not designed |
| Retrieval | Candidate passages | TBD | Not designed |
| Reranking | Precision on top-k | TBD | Not designed |
| Generation | Grounded answer synthesis | TBD | Not designed |
| Citation | Map claims → paper/section/page | TBD | Not designed |

## 5. Interfaces

API, CLI and UI: _to be defined._

## 6. Data model

Document, section, chunk and citation schemas: _to be defined._

## 7. Evaluation architecture

Test sets, retrieval metrics, answer and citation metrics, and regression
gates: _to be defined._

## 8. Security considerations

- Prompt injection from paper text must be handled as untrusted context.
- Secrets come only from the environment, never from source.
- The source dataset is mounted read-only from outside the repository.

## 9. Deployment

_To be defined._

## 10. Open questions

- Which PDF parser best handles the corpus's layouts, maths and tables?
  Answer from the Phase 1 profiling results.
- Should embeddings be local or hosted? Should the generation model be local
  or hosted?
- What vector store fits a corpus of this size?
- Is a web UI needed, or are an API/CLI enough?
