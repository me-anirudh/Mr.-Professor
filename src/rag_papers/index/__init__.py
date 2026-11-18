"""Embedding generation and vector storage (Phase 4, roadmap M3).

Modules:
- `config`: EmbeddingConfig and its identity hash (one hash = one embedding set).
- `embedder`: the `Embedder` protocol and the local sentence-transformers implementation.
- `inputs`: model input construction, hashing, and chunk / vector validation.
- `indexer`: incremental, resumable embedding into versioned sets; HNSW build; activation.
- `verify`: storage health checks, index recall and latency measurement.
"""
