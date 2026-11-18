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


def _embedding_set(conn, dims: int, key: str, status: str = "building") -> int:
    return conn.execute(
        "INSERT INTO embedding_sets (model_name, model_revision, dimensions, distance,"
        " normalized, max_input_tokens, input_template, config_hash, status)"
        " VALUES ('m', 'r', %s, 'cosine', true, 512, 't/v1', %s, %s) RETURNING id",
        (dims, key.ljust(64, "0"), status),
    ).fetchone()[0]


def _embed_row(conn, set_id: int, dims: int, vec: str) -> None:
    conn.execute(
        "INSERT INTO chunk_embeddings (chunk_id, embedding_set_id, dimensions, file_sha256,"
        " chunker_version, content_sha256, input_sha256, input_tokens, embedding)"
        " SELECT id, %s, %s, file_sha256, 'c', content_sha256, %s, 9, %s::vector FROM chunks",
        (set_id, dims, SHA_B, vec),
    )


def test_embedding_sets_prevent_mixing_and_support_partial_hnsw(conn) -> None:
    """0006: vectors are tied to one embedding set and its dimensions; one active set;
    per-set partial HNSW index over embedding::vector(dims) answers cosine queries."""
    from rag_papers.config import DEFAULT_EMBEDDING_DIMENSIONS as dim

    migrate.apply(conn)
    _seed(conn)
    small = _embedding_set(conn, dim, "a", "active")
    vec = "[" + ",".join(["0.1"] * dim) + "]"
    _embed_row(conn, small, dim, vec)
    conn.execute(
        f"CREATE INDEX hnsw_test ON chunk_embeddings USING hnsw"
        f" ((embedding::vector({dim})) vector_cosine_ops) WHERE embedding_set_id = {small}"
    )
    conn.commit()
    row = conn.execute(
        f"SELECT chunk_id, embedding::vector({dim}) <=> %s::vector AS d FROM chunk_embeddings"  # noqa: S608
        f" WHERE embedding_set_id = %s ORDER BY embedding::vector({dim}) <=> %s::vector LIMIT 1",
        (vec, small, vec),
    ).fetchone()
    assert row[1] < 1e-6
    # A vector whose length differs from its set's dimensions is rejected ...
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(
            "UPDATE chunk_embeddings SET embedding = '[1,2,3]'::vector WHERE embedding_set_id = %s",
            (small,),
        )
    conn.rollback()
    # ... and a row cannot claim different dimensions than its set.
    other = _embedding_set(conn, 3, "b")
    conn.commit()
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        _embed_row(conn, other, dim, vec)
    conn.rollback()
    # A second model with other dimensions coexists in its own set.
    _embed_row(conn, other, 3, "[1,2,3]")
    conn.commit()
    counts = dict(
        conn.execute(
            "SELECT embedding_set_id, count(*) FROM chunk_embeddings GROUP BY 1"
        ).fetchall()
    )
    assert counts == {small: 1, other: 1}
    with pytest.raises(psycopg.errors.UniqueViolation):  # only one active set
        conn.execute("UPDATE embedding_sets SET status = 'active' WHERE id = %s", (other,))
    conn.rollback()
    # Deleting the chunk removes its embeddings (no orphans).
    conn.execute("DELETE FROM chunks")
    assert conn.execute("SELECT count(*) FROM chunk_embeddings").fetchone()[0] == 0
    conn.rollback()


def test_0006_refuses_to_drop_nonempty_legacy_table(conn, tmp_path: Path) -> None:
    """0006 replaces the 0002 table only when it is empty (never discards vectors)."""
    for f in sorted(migrate.MIGRATIONS_DIR.glob("*.sql")):
        if f.name < "0006":
            shutil.copy(f, tmp_path / f.name)
    migrate.apply(conn, tmp_path)
    _seed(conn)
    vec = "[" + ",".join(["0.1"] * 384) + "]"
    conn.execute(
        "INSERT INTO chunk_embeddings (chunk_id, model_id, embedding)"
        " SELECT id, 'legacy', %s::vector FROM chunks",
        (vec,),
    )
    conn.commit()
    with pytest.raises(psycopg.errors.RaiseException):
        migrate.apply(conn)
    conn.rollback()
    assert conn.execute("SELECT count(*) FROM chunk_embeddings").fetchone()[0] == 1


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
