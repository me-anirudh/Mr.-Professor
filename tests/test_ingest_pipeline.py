"""End-to-end ingestion against a real PostgreSQL (pgserver) on a synthetic dataset."""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import replace
from pathlib import Path

import pymupdf
import pytest

from test_ingest_processing import _paper

pgserver = pytest.importorskip("pgserver")
psycopg = pytest.importorskip("psycopg")

from rag_papers.ingest import config as icfg  # noqa: E402
from rag_papers.ingest import report, store  # noqa: E402
from rag_papers.ingest.pipeline import run_ingestion  # noqa: E402


def _hashes(root: Path) -> dict[str, tuple[str, int]]:
    return {
        p.relative_to(root).as_posix(): (
            hashlib.sha256(p.read_bytes()).hexdigest(),
            p.stat().st_mtime_ns,
        )
        for p in root.rglob("*")
        if p.is_file()
    }


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    srv = pgserver.get_server(tmp_path_factory.mktemp("pg"), cleanup_mode="delete")
    yield srv
    srv.cleanup()


@pytest.fixture()
def conn(server):
    name = f"ingest_{abs(hash(object())) % 10**9}"
    with psycopg.connect(server.get_uri(), autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    with psycopg.connect(server.get_uri().rsplit("/", 1)[0] + f"/{name}") as c:
        yield c


@pytest.fixture()
def dataset(tmp_path: Path) -> Path:
    root = tmp_path / "papers"
    (root / "2401.00001").mkdir(parents=True)
    good = _paper(root / "2401.00001" / "paper.pdf")
    (root / "2401.00009").mkdir()
    shutil.copy(good, root / "2401.00009" / "paper.pdf")  # exact duplicate
    (root / "2401.00002").mkdir()
    (root / "2401.00002" / "paper.pdf").write_bytes(b"%PDF-1.7\n corrupted, no objects")
    (root / "2401.00003").mkdir()
    (root / "2401.00003" / "notes.docx").write_bytes(b"PK\x03\x04 not a pdf")
    (root / "misc").mkdir()
    shutil.copy(good, root / "misc" / "untitled.pdf")  # duplicate AND no identifier
    # Paper with an image-only page (needs OCR) and no registry record.
    doc = pymupdf.open()
    doc.new_page().insert_text(
        (72, 72), "A short note about reward hacking in agents. " * 8, fontsize=10
    )
    tp = pymupdf.open()
    tpage = tp.new_page(width=400, height=200)
    tpage.insert_text((20, 100), "Figure text recovered", fontsize=26)
    doc.new_page().insert_image(pymupdf.Rect(72, 72, 472, 272), pixmap=tpage.get_pixmap(dpi=150))
    (root / "2401.00004").mkdir()
    doc.save(root / "2401.00004" / "paper.pdf")
    return root


def _cfg() -> icfg.IngestConfig:
    return icfg.load_ingest_config(workers=2, offline_metadata=True, max_attempts=2)


def _count(conn, sql, params=()):
    return conn.execute(sql, params).fetchone()[0]


def test_end_to_end_ingestion(conn, dataset: Path, tmp_path: Path) -> None:
    before = _hashes(dataset)
    cache = tmp_path / "registry_cache"  # empty + offline: no registry records anywhere
    res = run_ingestion(conn, dataset, _cfg(), cache, log=lambda *_: None)
    assert res.counts["processed"] == 2, res.failed  # 2401.00001 and 2401.00004
    assert res.counts["failed"] == 1  # corrupted PDF
    statuses = dict(conn.execute("SELECT source_path, status FROM source_files").fetchall())
    assert statuses == {
        "2401.00001/paper.pdf": "processed",
        "2401.00004/paper.pdf": "processed",
        "2401.00002/paper.pdf": "failed",
        "2401.00009/paper.pdf": "duplicate",
        "2401.00003/notes.docx": "unsupported",
        "misc/untitled.pdf": "duplicate",
    }
    err = _count(conn, "SELECT last_error FROM source_files WHERE status = 'failed'")
    assert err.startswith("ExtractionError")

    # Provenance: every chunk's pages/blocks/section are consistent with its source blocks.
    sha = _count(conn, "SELECT sha256 FROM document_files WHERE arxiv_id = '2401.00001'")
    rows = conn.execute(
        "SELECT id, section_id, page_start, page_end, metadata, text FROM chunks"
        " WHERE file_sha256 = %s AND chunk_type <> 'parent'",
        (sha,),
    ).fetchall()
    assert rows
    for _id, section_id, p0, p1, meta, text in rows:
        blocks = conn.execute(
            "SELECT page_number, section_id, text FROM blocks WHERE"
            " file_sha256 = %s AND doc_ordinal = ANY(%s)",
            (sha, meta["block_ordinals"]),
        ).fetchall()
        assert len(blocks) == len(meta["block_ordinals"])
        assert {b[1] for b in blocks} == {section_id}
        assert (min(b[0] for b in blocks), max(b[0] for b in blocks)) == (p0, p1)
        assert all(b[2] in text for b in blocks)
    assert _count(conn, "SELECT count(*) FROM pages WHERE file_sha256 = %s", (sha,)) == 3
    assert _count(conn, "SELECT count(*) FROM chunks WHERE chunk_type = 'table'") == 1
    # OCR page captured with provenance; missing registry recorded, not invented.
    sha4 = _count(conn, "SELECT sha256 FROM document_files WHERE arxiv_id = '2401.00004'")
    assert "Figure text" in _count(
        conn, "SELECT clean_text FROM pages WHERE file_sha256 = %s AND page_number = 2", (sha4,)
    )
    assert _count(conn, "SELECT count(*) FROM chunks WHERE chunk_type = 'ocr_text'") == 1
    assert _count(conn, "SELECT title FROM documents WHERE arxiv_id = '2401.00004'") is None
    assert (
        _count(conn, "SELECT count(*) FROM ingestion_warnings WHERE code = 'registry_missing'") == 2
    )
    assert (
        _count(
            conn,
            "SELECT count(*) FROM document_metadata_resolved WHERE"
            " arxiv_id = '2401.00004' AND field = 'authors'",
        )
        == 0
    )

    # Idempotency: an identical second run changes nothing and duplicates nothing.
    counts = {
        t: _count(conn, f"SELECT count(*) FROM {t}")  # noqa: S608
        for t in ("chunks", "blocks", "sections", "pages", "document_files")
    }
    res2 = run_ingestion(conn, dataset, _cfg(), cache, log=lambda *_: None)
    assert res2.counts["unchanged"] == 2 and res2.counts["processed"] == 0
    assert counts == {
        t: _count(conn, f"SELECT count(*) FROM {t}")  # noqa: S608
        for t in counts
    }

    # Manual metadata correction survives reprocessing (forced by a chunker config change).
    store.set_manual_metadata(conn, "2401.00001", "venue", "Synthetic Conf 2024", "test")
    cfg3 = replace(_cfg(), chunk=replace(_cfg().chunk, target_tokens=200))
    res3 = run_ingestion(conn, dataset, cfg3, cache, only={"2401.00001"}, log=lambda *_: None)
    assert res3.counts["processed"] == 1
    assert (
        _count(conn, "SELECT chunker_version FROM document_files WHERE arxiv_id = '2401.00001'")
        == cfg3.chunker_version_tag()
    )
    assert (
        _count(
            conn,
            "SELECT value FROM document_metadata_resolved WHERE arxiv_id ="
            " '2401.00001' AND field = 'venue'",
        )
        == "Synthetic Conf 2024"
    )
    assert (
        _count(
            conn,
            "SELECT count(*) FROM chunks c WHERE c.file_sha256 = %s AND c.chunker_version <> %s",
            (sha, cfg3.chunker_version_tag()),
        )
        == 0
    )

    # A changed file for the same paper becomes the active version; the old one is kept.
    path = dataset / "2401.00004" / "paper.pdf"
    doc = pymupdf.open(path)
    doc[0].insert_text((72, 300), "Revised version paragraph about oversight.", fontsize=10)
    doc.save(dataset / "2401.00004" / "paper_v2.tmp")
    doc.close()
    (dataset / "2401.00004" / "paper_v2.tmp").replace(path)
    before["2401.00004/paper.pdf"] = None  # we modified it deliberately for this step
    run_ingestion(conn, dataset, _cfg(), cache, log=lambda *_: None)
    assert _count(conn, "SELECT count(*) FROM document_files WHERE arxiv_id = '2401.00004'") == 2
    assert (
        _count(
            conn, "SELECT count(*) FROM document_files WHERE arxiv_id = '2401.00004' AND is_active"
        )
        == 1
    )

    # Report renders from the database.
    md = report.render(report.collect(conn))
    assert "## Metadata coverage" in md and "Failed documents" in md

    # Originals untouched (except the file this test rewrote on purpose).
    after = _hashes(dataset)
    for rel, val in before.items():
        if val is not None:
            assert after[rel] == val, rel


def test_interrupted_run_keeps_completed_documents(
    conn, dataset: Path, tmp_path: Path, monkeypatch
):
    """Each stored document is a durable checkpoint: a run killed after the first document
    keeps it (visible from another connection) and the next run resumes with the rest."""
    real = store.store_document
    calls = []

    def store_then_crash(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt  # simulated kill while storing the second document
        return real(*args, **kwargs)

    monkeypatch.setattr(store, "store_document", store_then_crash)
    cache = tmp_path / "registry_cache"
    with pytest.raises(KeyboardInterrupt):
        run_ingestion(conn, dataset, _cfg(), cache, log=lambda *_: None)
    with psycopg.connect(conn.info.dsn) as other:  # sees only committed data
        assert _count(other, "SELECT count(*) FROM document_files") == 1
        assert _count(other, "SELECT count(*) FROM chunks") > 0
        last = other.execute("SELECT status FROM ingestion_runs ORDER BY id DESC LIMIT 1")
        assert last.fetchone()[0] == "failed"

    monkeypatch.setattr(store, "store_document", real)
    res = run_ingestion(conn, dataset, _cfg(), cache, log=lambda *_: None)
    assert res.counts["unchanged"] == 1 and res.counts["processed"] == 1, res.counts
