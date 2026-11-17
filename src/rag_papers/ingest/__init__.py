"""Phase 3 ingestion pipeline.

Stages: discover → extract → normalise → structure → metadata → chunk → store.

Run with `python -m rag_papers.ingest --help`. Every stage is a pure function over in-memory
dataclasses (see `models.py`); only `store.py` touches the database. Source PDFs are opened
read-only and treated as untrusted data: their text is measured and stored, never executed
or interpreted as instructions.
"""
