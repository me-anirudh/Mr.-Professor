"""Retrieval engine (Phase 5, roadmap M4).

Stages (each independently callable and inspectable; ARCHITECTURE §8.2, §16):

    query  -> query.QueryProcessor     normalise, parse explicit filters, classify intent,
                                       optional acronym expansion / comparison decomposition
           -> filters.compile_filters  metadata filters -> allowed files + chunk predicate
           -> dense.DenseRetriever     pgvector HNSW (or exact) cosine search
           -> lexical.BM25Retriever    BM25 over a research-aware tokenizer (bm25s)
              lexical.FTSRetriever     PostgreSQL built-in full-text search (comparison)
           -> fusion                   RRF (default) or normalised-score fusion
           -> dedupe                   collapse identical chunk texts; per-paper cap
           -> rerank.CrossEncoderReranker (optional; off by default, see evaluation)
           -> context.ContextBuilder   neighbour / parent expansion within a token budget
           -> pipeline.RetrievalPipeline  orchestration, timings, provenance, trace

Every result carries document, section, page and chunk provenance plus the per-stage
ranks and raw scores that produced it. Scores are ranking signals, not probabilities.
"""
