-- 0003: true BM25 lexical index via pg_textsearch (PostgreSQL 17/18, Linux image in deploy/).
-- requires-extension: pg_textsearch
-- Skipped automatically where the extension is unavailable (e.g. the pgserver test database);
-- retrieval then falls back to the built-in GIN/ts_rank_cd index from 0001.
CREATE EXTENSION IF NOT EXISTS pg_textsearch;

CREATE INDEX chunks_bm25 ON chunks USING bm25 (text) WITH (text_config = 'english');
