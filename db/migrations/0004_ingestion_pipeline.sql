-- 0004: ingestion pipeline support (Phase 3). Portable: PostgreSQL 16+, no extensions.
-- Adds file-level status tracking, raw vs normalised text, block-level provenance,
-- per-field metadata provenance with manual overrides, structured warnings, and the
-- parser/chunker versions that drive reprocessing.

-- Every file discovery saw, including unsupported, corrupted and duplicate files.
CREATE TABLE source_files (
    source_path   text PRIMARY KEY,           -- relative to DATASET_DIR, '/' separators
    sha256        char(64),                   -- NULL only if the file could not be read
    size_bytes    bigint,
    extension     text NOT NULL,
    detected_type text NOT NULL,              -- from magic bytes, not the extension
    document_id   text,                       -- arXiv ID when resolvable
    status        text NOT NULL CHECK (status IN ('discovered', 'processed', 'unchanged',
                      'duplicate', 'unsupported', 'failed', 'no_identifier')),
    duplicate_of  text,                       -- canonical source_path for exact duplicates
    attempts      integer NOT NULL DEFAULT 0,
    last_error    text,
    last_run_id   bigint REFERENCES ingestion_runs (id),
    first_seen_at timestamptz NOT NULL DEFAULT now(),
    updated_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX source_files_status ON source_files (status);
CREATE INDEX source_files_sha ON source_files (sha256);

-- Documents without a registry record keep NULL title/authors instead of invented values.
ALTER TABLE documents ALTER COLUMN title DROP NOT NULL;
ALTER TABLE documents ALTER COLUMN authors DROP NOT NULL;

-- Versions that produced a file's derived rows; a change triggers reprocessing.
ALTER TABLE document_files
    ADD COLUMN parser_version  text,
    ADD COLUMN chunker_version text,
    ADD COLUMN config_hash     text,
    ADD COLUMN processed_at    timestamptz,
    ADD COLUMN warning_count   integer NOT NULL DEFAULT 0;

-- Raw extracted text and the normalised text are both kept (raw is never overwritten).
ALTER TABLE pages
    ADD COLUMN raw_text        text NOT NULL DEFAULT '',
    ADD COLUMN clean_text      text NOT NULL DEFAULT '',
    ADD COLUMN page_class      text NOT NULL DEFAULT 'text'
               CHECK (page_class IN ('text', 'image_only', 'blank_or_minimal')),
    ADD COLUMN image_coverage  real NOT NULL DEFAULT 0,
    ADD COLUMN width           real,
    ADD COLUMN height          real;

-- Layout blocks in reading order: the provenance unit every chunk points back to.
CREATE TABLE blocks (
    id            bigserial PRIMARY KEY,
    file_sha256   char(64) NOT NULL REFERENCES document_files (sha256) ON DELETE CASCADE,
    doc_ordinal   integer NOT NULL,            -- position in the whole document
    page_number   integer NOT NULL,
    block_type    text NOT NULL CHECK (block_type IN ('paragraph', 'heading', 'caption',
                      'table', 'table_cell', 'equation', 'footnote', 'code', 'reference',
                      'ocr_text', 'margin', 'arxiv_stamp', 'duplicate', 'empty')),
    raw_text      text NOT NULL,               -- exactly as extracted
    text          text NOT NULL,               -- normalised ('' for excluded types)
    bbox          real[],                      -- x0, y0, x1, y1 in PDF points; NULL for fallback text
    font_size     real,
    is_bold       boolean,
    extractor     text NOT NULL,
    section_id    bigint REFERENCES sections (id) ON DELETE SET NULL,
    metadata      jsonb NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (file_sha256, doc_ordinal)
);
CREATE INDEX blocks_section ON blocks (section_id);

-- Chunks point at the contiguous block range they were built from.
ALTER TABLE chunks
    ADD COLUMN block_start     integer,       -- doc_ordinal of the first source block
    ADD COLUMN block_end       integer,       -- doc_ordinal of the last source block
    ADD COLUMN chunker_version text;
ALTER TABLE chunks DROP CONSTRAINT chunks_chunk_type_check;
ALTER TABLE chunks ADD CONSTRAINT chunks_chunk_type_check
    CHECK (chunk_type IN ('body', 'abstract', 'front_matter', 'table', 'figure_caption',
                          'equation', 'algorithm', 'code', 'footnote', 'reference',
                          'appendix', 'template', 'ocr_text', 'parent'));

-- Metadata with provenance: one row per (paper, field, source). Never overwritten by a
-- lower-priority source; 'manual' rows are corrections entered through the CLI.
CREATE TABLE document_metadata (
    arxiv_id    text NOT NULL REFERENCES documents (arxiv_id) ON DELETE CASCADE,
    field       text NOT NULL CHECK (field IN ('title', 'authors', 'year', 'published_at',
                    'doi', 'abstract', 'keywords', 'venue', 'publisher', 'research_domain',
                    'categories', 'document_type', 'original_filename', 'arxiv_version')),
    source      text NOT NULL CHECK (source IN ('manual', 'arxiv_registry', 'pdf_info',
                    'pdf_text', 'derived')),
    value       jsonb NOT NULL,
    confidence  text NOT NULL CHECK (confidence IN ('verified', 'high', 'medium', 'low')),
    note        text,
    recorded_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (arxiv_id, field, source)
);

-- Highest-priority value per field. A field with no row at all is *missing*.
CREATE VIEW document_metadata_resolved AS
SELECT DISTINCT ON (arxiv_id, field)
       arxiv_id, field, value, source, confidence
FROM document_metadata
ORDER BY arxiv_id, field,
         CASE source WHEN 'manual' THEN 0 WHEN 'arxiv_registry' THEN 1 WHEN 'pdf_info' THEN 2
                     WHEN 'pdf_text' THEN 3 ELSE 4 END;

-- Structured warnings and errors from every stage (never silently dropped).
CREATE TABLE ingestion_warnings (
    id           bigserial PRIMARY KEY,
    run_id       bigint REFERENCES ingestion_runs (id) ON DELETE CASCADE,
    source_path  text NOT NULL,
    file_sha256  char(64),
    page_number  integer,
    stage        text NOT NULL,                -- discover | extract | normalize | structure | metadata | chunk | store
    code         text NOT NULL,
    severity     text NOT NULL CHECK (severity IN ('info', 'warning', 'error')),
    message      text NOT NULL,
    created_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ingestion_warnings_file ON ingestion_warnings (file_sha256);
