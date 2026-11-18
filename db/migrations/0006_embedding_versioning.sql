-- 0006: versioned embedding sets (Phase 4).
--
-- An embedding set is one immutable embedding configuration: model + pinned revision +
-- dimensions + distance + normalisation + input template. Every vector belongs to exactly
-- one set, and its dimension is tied to the set by a composite foreign key plus a CHECK,
-- so vectors of different models or dimensions cannot be mixed. A new model is a new set
-- built next to the active one; it becomes active only after validation (one active set).
--
-- chunk_embeddings: one row per (chunk, set) for the chunks being searched. Rows record the
--   document version (file_sha256), chunker version and content hash they were made from.
-- embedding_cache: content-addressed vectors (set, sha256 of the exact model input). Chunk
--   ids are regenerated when Phase 3 reprocesses a file, which cascades chunk_embeddings
--   away; unchanged inputs are then restored from the cache instead of being re-embedded.
-- HNSW indexes are partial per set (created by the indexer once the set is complete), using
--   the expression embedding::vector(<dims>) as pgvector documents for mixed dimensions.

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM chunk_embeddings) THEN
        RAISE EXCEPTION '0006 replaces chunk_embeddings, which is not empty; migrate its rows first';
    END IF;
END $$;
DROP TABLE chunk_embeddings;  -- the empty 0002 table (and its unversioned HNSW index)

CREATE TABLE embedding_sets (
    id                serial PRIMARY KEY,
    model_name        text NOT NULL,                  -- e.g. 'BAAI/bge-small-en-v1.5'
    model_revision    text NOT NULL,                  -- pinned Hugging Face commit
    dimensions        integer NOT NULL CHECK (dimensions BETWEEN 1 AND 2000),
    distance          text NOT NULL CHECK (distance IN ('cosine')),
    normalized        boolean NOT NULL,
    max_input_tokens  integer NOT NULL CHECK (max_input_tokens > 0),
    input_template    text NOT NULL,                  -- versioned name of the input builder
    query_instruction text,                           -- prefix for queries (passages: none)
    config            jsonb NOT NULL DEFAULT '{}'::jsonb,
    config_hash       char(64) NOT NULL UNIQUE,       -- identity: same config => same set
    status            text NOT NULL DEFAULT 'building'
                      CHECK (status IN ('building', 'ready', 'active', 'retired')),
    created_at        timestamptz NOT NULL DEFAULT now(),
    validated_at      timestamptz,
    activated_at      timestamptz,
    retired_at        timestamptz,
    stats             jsonb NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (id, dimensions)
);
-- At most one active set: retrieval never has to choose between models.
CREATE UNIQUE INDEX embedding_sets_one_active ON embedding_sets ((true)) WHERE status = 'active';

CREATE TABLE chunk_embeddings (
    chunk_id          bigint NOT NULL REFERENCES chunks (id) ON DELETE CASCADE,
    embedding_set_id  integer NOT NULL,
    dimensions        integer NOT NULL,
    file_sha256       char(64) NOT NULL REFERENCES document_files (sha256) ON DELETE CASCADE,
    chunker_version   text NOT NULL,
    content_sha256    char(64) NOT NULL,              -- chunks.content_sha256 when embedded
    input_sha256      char(64) NOT NULL,              -- sha256 of the exact model input
    input_tokens      integer NOT NULL CHECK (input_tokens > 0),
    embedding         vector NOT NULL CHECK (vector_dims(embedding) = dimensions),
    created_at        timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (chunk_id, embedding_set_id),
    FOREIGN KEY (embedding_set_id, dimensions)
        REFERENCES embedding_sets (id, dimensions) ON DELETE CASCADE
);
CREATE INDEX chunk_embeddings_set ON chunk_embeddings (embedding_set_id);
CREATE INDEX chunk_embeddings_file ON chunk_embeddings (file_sha256);

CREATE TABLE embedding_cache (
    embedding_set_id  integer NOT NULL,
    dimensions        integer NOT NULL,
    input_sha256      char(64) NOT NULL,
    embedding         vector NOT NULL CHECK (vector_dims(embedding) = dimensions),
    created_at        timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (embedding_set_id, input_sha256),
    FOREIGN KEY (embedding_set_id, dimensions)
        REFERENCES embedding_sets (id, dimensions) ON DELETE CASCADE
);

CREATE TABLE embedding_runs (
    id                serial PRIMARY KEY,
    embedding_set_id  integer NOT NULL REFERENCES embedding_sets (id) ON DELETE CASCADE,
    started_at        timestamptz NOT NULL DEFAULT now(),
    finished_at       timestamptz,
    status            text NOT NULL DEFAULT 'running'
                      CHECK (status IN ('running', 'succeeded', 'partial', 'failed')),
    args              jsonb NOT NULL DEFAULT '{}'::jsonb,
    stats             jsonb NOT NULL DEFAULT '{}'::jsonb,
    error             text
);

-- Chunks that could not be embedded (latest outcome per chunk and set). Cleared on success.
CREATE TABLE embedding_failures (
    embedding_set_id  integer NOT NULL REFERENCES embedding_sets (id) ON DELETE CASCADE,
    chunk_id          bigint NOT NULL REFERENCES chunks (id) ON DELETE CASCADE,
    run_id            integer REFERENCES embedding_runs (id) ON DELETE SET NULL,
    reason            text NOT NULL
                      CHECK (reason IN ('invalid_input', 'too_long', 'model_error', 'invalid_vector')),
    detail            text,
    attempts          integer NOT NULL DEFAULT 1,
    updated_at        timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (embedding_set_id, chunk_id)
);
-- (chunks.file_sha256 lookups already use the UNIQUE (file_sha256, ordinal) index.)
