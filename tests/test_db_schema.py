"""Migration runner + schema tests against a real PostgreSQL (pgserver: PG 16.2, pgvector 0.6.2).

Skipped when pgserver is not installed. Each test module run starts a throwaway cluster in
a temp directory that is deleted afterwards.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

pgserver = pytest.importorskip("pgserver")
psycopg = pytest.importorskip("psycopg")

from rag_papers.db import migrate  # noqa: E402

SHA_A = "a" * 64
SHA_B = "b" * 64


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    srv = pgserver.get_server(tmp_path_factory.mktemp("pg"), cleanup_mode="delete")
    yield srv
    srv.cleanup()


@pytest.fixture()
def conn(server):
    """A fresh database per test."""
    name = f"t_{abs(hash(object())) % 10**9}"
    with psycopg.connect(server.get_uri(), autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    uri = server.get_uri().rsplit("/", 1)[0] + f"/{name}"
    with psycopg.connect(uri) as c:
        yield c
    with psycopg.connect(server.get_uri(), autocommit=True) as admin:
        admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


def _seed(conn) -> None:
    conn.execute(
        "INSERT INTO documents (arxiv_id, title, authors) VALUES "
        "('2401.00001', 'Paper', ARRAY['A. Author'])"
    )
    conn.execute(
        "INSERT INTO document_files (sha256, arxiv_id, source_path, size_bytes,"
        " page_count, pdf_class) VALUES (%s, '2401.00001', '2401.00001/paper.pdf',"
        " 100, 3, 'digital')",
        (SHA_A,),
    )
    conn.execute(
        "INSERT INTO sections (file_sha256, ordinal, level, heading, heading_source,"
        " page_start, page_end) VALUES (%s, 0, 1, '1 Introduction', 'outline', 1, 2)",
        (SHA_A,),
    )
    conn.execute(
        "INSERT INTO chunks (file_sha256, arxiv_id, section_id, ordinal, chunk_type,"
        " section_path, text, page_start, page_end, token_count, content_sha256)"
        " SELECT %s, '2401.00001', id, 0, 'body', '1 Introduction',"
        " 'Reward hacking occurs when policies exploit reward models.', 1, 1, 9, %s"
        " FROM sections",
        (SHA_A, SHA_B),
    )


def test_repository_migrations_apply_and_are_idempotent(conn) -> None:
    first = migrate.apply(conn)
    assert "0001_core_schema" in first["applied"]
    assert "0002_embeddings" in first["applied"]
    assert any(
        s.startswith("0003_bm25_pg_textsearch") and "pg_textsearch" in s for s in first["skipped"]
    )  # extension absent on pgserver
    second = migrate.apply(conn)
    assert second["applied"] == []
    rows = conn.execute("SELECT version FROM schema_migrations ORDER BY 1").fetchall()
    expected = [m.version for m in migrate.discover() if "pg_textsearch" not in m.requires]
    assert [r[0] for r in rows] == expected  # every migration except the skipped BM25 one
    assert 3 not in expected


def test_modified_applied_migration_is_rejected(conn, tmp_path: Path) -> None:
    d = tmp_path / "m"
    d.mkdir()
    (d / "0001_t.sql").write_text("CREATE TABLE t (id int);")
    migrate.apply(conn, d)
    (d / "0001_t.sql").write_text("CREATE TABLE t (id bigint);")
    with pytest.raises(migrate.MigrationError, match="modified"):
        migrate.apply(conn, d)


def test_bad_names_and_duplicate_versions_rejected(tmp_path: Path) -> None:
    (tmp_path / "1_bad.sql").write_text("select 1;")
    with pytest.raises(migrate.MigrationError, match="bad migration file name"):
        migrate.discover(tmp_path)
    shutil.rmtree(tmp_path)
    tmp_path.mkdir()
    (tmp_path / "0001_a.sql").write_text("select 1;")
    (tmp_path / "0001_b.sql").write_text("select 1;")
    with pytest.raises(migrate.MigrationError, match="duplicate"):
        migrate.discover(tmp_path)


def test_failed_migration_rolls_back(conn, tmp_path: Path) -> None:
    (tmp_path / "0001_ok.sql").write_text("CREATE TABLE ok (id int);")
    (tmp_path / "0002_broken.sql").write_text("CREATE TABLE half (id int); SELECT nope;")
    with pytest.raises(psycopg.errors.UndefinedColumn):
        migrate.apply(conn, tmp_path)
    conn.rollback()
    assert conn.execute("SELECT to_regclass('half')").fetchone()[0] is None
    assert conn.execute("SELECT count(*) FROM schema_migrations").fetchone()[0] == 1


def test_schema_constraints_and_cascades(conn) -> None:
    migrate.apply(conn)
    _seed(conn)
    conn.commit()
    # tsvector generated + GIN-searchable
    hit = conn.execute(
        "SELECT count(*) FROM chunks WHERE tsv @@ plainto_tsquery('english', 'reward hacking')"
    ).fetchone()[0]
    assert hit == 1
    # only one active file per paper
    with pytest.raises(psycopg.errors.UniqueViolation):
        conn.execute(
            "INSERT INTO document_files (sha256, arxiv_id, source_path, size_bytes,"
            " page_count, pdf_class) VALUES (%s, '2401.00001', 'x.pdf', 1, 1,"
            " 'digital')",
            (SHA_B,),
        )
    conn.rollback()
    # invalid arXiv id and invalid chunk type rejected
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(
            "INSERT INTO documents (arxiv_id, title, authors) VALUES ('not-an-id', 't', '{}')"
        )
    conn.rollback()
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("UPDATE chunks SET chunk_type = 'banana'")
    conn.rollback()
    # deleting a paper cascades to files, sections, chunks
    conn.execute("DELETE FROM documents WHERE arxiv_id = '2401.00001'")
    for table in ("document_files", "sections", "chunks"):
        assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0  # noqa: S608
    conn.commit()


def test_embeddings_dimension_matches_settings_and_ann_query_works(conn) -> None:
    from rag_papers.config import DEFAULT_EMBEDDING_DIMENSIONS

    migrate.apply(conn)
    _seed(conn)
    dim = conn.execute(
        "SELECT atttypmod FROM pg_attribute WHERE attrelid = 'chunk_embeddings'::regclass"
        " AND attname = 'embedding'"
    ).fetchone()[0]
    assert dim == DEFAULT_EMBEDDING_DIMENSIONS
    vec = "[" + ",".join(["0.1"] * dim) + "]"
    conn.execute(
        "INSERT INTO chunk_embeddings (chunk_id, model_id, embedding)"
        " SELECT id, 'test-model', %s::vector FROM chunks",
        (vec,),
    )
    row = conn.execute(
        "SELECT chunk_id, embedding <=> %s::vector AS d FROM chunk_embeddings"
        " ORDER BY embedding <=> %s::vector LIMIT 1",
        (vec, vec),
    ).fetchone()
    assert row[1] < 1e-6
    with pytest.raises(psycopg.errors.DataException):
        conn.execute(
            "INSERT INTO chunk_embeddings (chunk_id, model_id, embedding)"
            " SELECT id, 'bad', '[1,2,3]'::vector FROM chunks"
        )
    conn.rollback()


def test_ingestion_schema_0004(conn) -> None:
    """0004: source tracking, block provenance, metadata provenance view, nullable title."""
    migrate.apply(conn)
    _seed(conn)
    conn.execute("INSERT INTO documents (arxiv_id) VALUES ('2401.00002')")  # no registry data
    conn.execute(
        "INSERT INTO source_files (source_path, sha256, extension, detected_type, status)"
        " VALUES ('x/paper.pdf', %s, '.pdf', 'pdf', 'processed')",
        (SHA_A,),
    )
    conn.execute(
        "INSERT INTO blocks (file_sha256, doc_ordinal, page_number, block_type, raw_text,"
        " text, extractor) VALUES (%s, 0, 1, 'paragraph', 'Reward hack-\ning', 'Reward hacking',"
        " 'pymupdf-dict')",
        (SHA_A,),
    )
    for source, value in [
        ("pdf_text", '"Heuristic"'),
        ("arxiv_registry", '"Registry"'),
        ("manual", '"Corrected"'),
    ]:
        conn.execute(
            "INSERT INTO document_metadata (arxiv_id, field, source, value, confidence)"
            " VALUES ('2401.00001', 'title', %s, %s::jsonb, 'high')",
            (source, value),
        )
    row = conn.execute(
        "SELECT value, source FROM document_metadata_resolved"
        " WHERE arxiv_id = '2401.00001' AND field = 'title'"
    ).fetchone()
    assert row == ("Corrected", "manual")  # manual beats registry beats PDF text
    conn.execute("DELETE FROM document_metadata WHERE source = 'manual'")
    row = conn.execute(
        "SELECT source FROM document_metadata_resolved WHERE field = 'title'"
    ).fetchone()
    assert row[0] == "arxiv_registry"
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("UPDATE source_files SET status = 'weird'")
    conn.rollback()
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(
            "INSERT INTO document_metadata (arxiv_id, field, source, value, confidence)"
            " VALUES ('2401.00001', 'favourite_colour', 'manual', '1', 'high')"
        )
    conn.rollback()
