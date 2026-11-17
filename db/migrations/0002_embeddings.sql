-- 0002: chunk embeddings (pgvector >= 0.5; tested on pgvector 0.6.2, deployed with 0.8.7).
-- Model selected in Phase 2 by the pre-registered rule (docs/experiments/RETRIEVAL_BENCHMARK.md):
-- BAAI/bge-small-en-v1.5, 384 dimensions, cosine similarity on normalised vectors.
-- A different model with different dimensions requires a new migration (new column/table);
-- rows are keyed by model_id so two models can coexist during a migration.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE chunk_embeddings (
    chunk_id    bigint NOT NULL REFERENCES chunks (id) ON DELETE CASCADE,
    model_id    text   NOT NULL,                 -- e.g. 'BAAI/bge-small-en-v1.5@<revision>'
    embedding   vector(384) NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (chunk_id, model_id)
);

-- HNSW with pgvector defaults (m = 16, ef_construction = 64); cosine distance (<=>).
CREATE INDEX chunk_embeddings_hnsw ON chunk_embeddings
    USING hnsw (embedding vector_cosine_ops);
