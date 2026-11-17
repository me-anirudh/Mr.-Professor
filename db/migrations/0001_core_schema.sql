-- 0001: core relational schema (portable: PostgreSQL 16+, no extensions required).
-- Requirements: ARCHITECTURE.md DR-6, DR-8..DR-11, DR-14. Embeddings: 0002. BM25: 0003.

-- Ingestion runs: every write to documents/chunks happens inside a recorded run.
CREATE TABLE ingestion_runs (
    id               bigserial PRIMARY KEY,
    started_at       timestamptz NOT NULL DEFAULT now(),
    finished_at      timestamptz,
    status           text NOT NULL DEFAULT 'running'
                     CHECK (status IN ('running', 'succeeded', 'failed', 'partial')),
    pipeline_version text NOT NULL,             -- semantic version of parsing+chunking code
    config           jsonb NOT NULL DEFAULT '{}'::jsonb,
    stats            jsonb NOT NULL DEFAULT '{}'::jsonb,
    error            text
);

-- One row per arXiv paper. Verified registry metadata only (DR-9).
CREATE TABLE documents (
    arxiv_id              text PRIMARY KEY CHECK (arxiv_id ~ '^\d{4}\.\d{4,5}$'),
    title                 text NOT NULL,
    authors               text[] NOT NULL,
    abstract              text,
    published_at          timestamptz,
    registry_updated_at   timestamptz,
    registry_latest_version integer CHECK (registry_latest_version > 0),
    primary_category      text,
    categories            text[] NOT NULL DEFAULT '{}',
    doi                   text,
    journal_ref           text,
    comment               text,
    registry_fetched_at   timestamptz,
    created_at            timestamptz NOT NULL DEFAULT now()
);

-- One row per ingested PDF file (content-addressed). A paper may gain new versions;
-- exactly one file per paper is active for retrieval.
CREATE TABLE document_files (
    sha256            char(64) PRIMARY KEY CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    arxiv_id          text NOT NULL REFERENCES documents (arxiv_id) ON DELETE CASCADE,
    ingested_version  integer CHECK (ingested_version > 0),  -- from PDF margin stamp; NULL if absent
    source_path       text NOT NULL,            -- relative to DATASET_DIR, never absolute
    size_bytes        bigint NOT NULL CHECK (size_bytes > 0),
    page_count        integer NOT NULL CHECK (page_count > 0),
    pdf_class         text NOT NULL CHECK (pdf_class IN ('digital', 'mixed', 'scanned', 'scanned_with_ocr_layer')),
    quality_flags     text[] NOT NULL DEFAULT '{}',
    is_active         boolean NOT NULL DEFAULT true,
    ingestion_run_id  bigint REFERENCES ingestion_runs (id),
    ingested_at       timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX document_files_one_active ON document_files (arxiv_id) WHERE is_active;

-- Per-page extraction record: quality gate inputs and which extractor produced the text (DR-2).
CREATE TABLE pages (
    file_sha256        char(64) NOT NULL REFERENCES document_files (sha256) ON DELETE CASCADE,
    page_number        integer NOT NULL CHECK (page_number > 0),   -- 1-based, as printed in citations
    extractor          text NOT NULL,           -- e.g. 'pymupdf-text', 'pypdf' (fallback)
    plain_chars        integer NOT NULL CHECK (plain_chars >= 0),
    structured_chars   integer NOT NULL CHECK (structured_chars >= 0),
    single_char_line_ratio real NOT NULL,
    garbage_ratio      real NOT NULL,
    gate_passed        boolean NOT NULL,
    PRIMARY KEY (file_sha256, page_number)
);

-- Section tree (outline or detected headings). Chunks never cross section boundaries (DR-8).
CREATE TABLE sections (
    id            bigserial PRIMARY KEY,
    file_sha256   char(64) NOT NULL REFERENCES document_files (sha256) ON DELETE CASCADE,
    parent_id     bigint REFERENCES sections (id) ON DELETE CASCADE,
    ordinal       integer NOT NULL,             -- document order
    level         smallint NOT NULL CHECK (level BETWEEN 0 AND 6),
    heading       text NOT NULL,
    section_type  text NOT NULL DEFAULT 'body'
                  CHECK (section_type IN ('front_matter', 'abstract', 'body', 'references',
                                          'appendix', 'acknowledgments', 'template')),
    heading_source text NOT NULL CHECK (heading_source IN ('outline', 'font_heuristic', 'synthetic')),
    page_start    integer NOT NULL,
    page_end      integer NOT NULL CHECK (page_end >= page_start),
    UNIQUE (file_sha256, ordinal)
);

-- Retrievable units. Parent chunks give generation context; child chunks are matched (Section 9).
CREATE TABLE chunks (
    id             bigserial PRIMARY KEY,
    file_sha256    char(64) NOT NULL REFERENCES document_files (sha256) ON DELETE CASCADE,
    arxiv_id       text NOT NULL REFERENCES documents (arxiv_id) ON DELETE CASCADE, -- denormalised filter
    section_id     bigint REFERENCES sections (id) ON DELETE SET NULL,
    parent_chunk_id bigint REFERENCES chunks (id) ON DELETE CASCADE,
    ordinal        integer NOT NULL,
    chunk_type     text NOT NULL
                   CHECK (chunk_type IN ('body', 'abstract', 'table', 'figure_caption',
                                         'equation', 'algorithm', 'reference', 'appendix',
                                         'template', 'parent')),
    section_path   text NOT NULL,               -- e.g. '3 Method > 3.2 Training'
    text           text NOT NULL CHECK (length(text) > 0),
    page_start     integer NOT NULL,
    page_end       integer NOT NULL CHECK (page_end >= page_start),
    token_count    integer NOT NULL CHECK (token_count > 0),
    content_sha256 char(64) NOT NULL,
    metadata       jsonb NOT NULL DEFAULT '{}'::jsonb,
    tsv            tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    created_at     timestamptz NOT NULL DEFAULT now(),
    UNIQUE (file_sha256, ordinal)
);
CREATE INDEX chunks_arxiv_id ON chunks (arxiv_id);
CREATE INDEX chunks_type ON chunks (chunk_type);
CREATE INDEX chunks_parent ON chunks (parent_chunk_id);
-- Built-in full-text index: always present; the lexical fallback when pg_textsearch (0003)
-- is unavailable, and the Boolean/phrase filter in every environment.
CREATE INDEX chunks_tsv ON chunks USING gin (tsv);

-- Conversations (DR-13: user text and model output are stored as data, never executed).
CREATE TABLE conversations (
    id          uuid PRIMARY KEY,
    created_at  timestamptz NOT NULL DEFAULT now(),
    title       text
);

CREATE TABLE messages (
    id               bigserial PRIMARY KEY,
    conversation_id  uuid NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
    role             text NOT NULL CHECK (role IN ('user', 'assistant')),
    content          text NOT NULL,
    model            text,                       -- generation model id for assistant turns
    usage            jsonb,                      -- token usage reported by the provider
    created_at       timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX messages_conversation ON messages (conversation_id, id);

-- Every citation shown to a user, with its verification outcome (DR-10, Section 10).
CREATE TABLE answer_citations (
    id             bigserial PRIMARY KEY,
    message_id     bigint NOT NULL REFERENCES messages (id) ON DELETE CASCADE,
    chunk_id       bigint REFERENCES chunks (id) ON DELETE SET NULL,
    ordinal        integer NOT NULL,
    cited_text     text NOT NULL,
    verified       boolean NOT NULL,
    verification   jsonb NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (message_id, ordinal)
);

-- Per-request retrieval trace for debugging and offline evaluation.
CREATE TABLE retrieval_traces (
    id             bigserial PRIMARY KEY,
    message_id     bigint REFERENCES messages (id) ON DELETE CASCADE,
    query          text NOT NULL,
    filters        jsonb NOT NULL DEFAULT '{}'::jsonb,
    stages         jsonb NOT NULL,              -- {stage: [{chunk_id, score, rank}], ...}
    latency_ms     jsonb NOT NULL,              -- {stage: ms}
    created_at     timestamptz NOT NULL DEFAULT now()
);
