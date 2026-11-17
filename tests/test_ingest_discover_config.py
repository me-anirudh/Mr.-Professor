from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from rag_papers.ingest import config as ic
from rag_papers.ingest.discover import discover, resolve_document_id


@pytest.fixture()
def dataset(tmp_path: Path, pdf_factory) -> Path:
    root = tmp_path / "papers"
    a = pdf_factory(root / "2401.00001" / "paper.pdf", [[("Hello", 12)]])
    (root / "2401.00002").mkdir()
    shutil.copy(a, root / "2401.00002" / "paper.pdf")  # exact duplicate
    pdf_factory(root / "nested" / "2402.11111v3.pdf", [[("Id from filename", 12)]])
    pdf_factory(root / "misc" / "notes.pdf", [[("No identifier", 12)]])
    (root / "2403.00003").mkdir()
    (root / "2403.00003" / "paper.pdf").write_bytes(b"this is not a pdf")
    (root / "2404.00004").mkdir()
    (root / "2404.00004" / "paper.docx").write_bytes(b"PK\x03\x04 fake docx")
    (root / "2405.00005").mkdir()
    (root / "2405.00005" / "empty.pdf").write_bytes(b"")
    (root / "Thumbs.db").write_bytes(b"x")
    return root


def test_resolve_document_id() -> None:
    assert resolve_document_id("2401.00001/paper.pdf") == "2401.00001"
    assert resolve_document_id("2401.00001v2/paper.pdf") == "2401.00001"
    assert resolve_document_id("x/2402.11111v3.pdf") == "2402.11111"
    assert resolve_document_id("misc/notes.pdf") is None
    assert resolve_document_id("12345.678901/x.pdf") is None  # not an arXiv pattern


def test_discover_statuses(dataset: Path) -> None:
    files = {f.source_path: f for f in discover(dataset)}
    assert "Thumbs.db" not in files
    assert files["2401.00001/paper.pdf"].status == "discovered"
    dup = files["2401.00002/paper.pdf"]
    assert dup.status == "duplicate" and dup.duplicate_of == "2401.00001/paper.pdf"
    assert files["nested/2402.11111v3.pdf"].document_id == "2402.11111"
    assert files["misc/notes.pdf"].status == "no_identifier"
    assert files["2403.00003/paper.pdf"].status == "unsupported"  # .pdf name, not PDF bytes
    assert files["2404.00004/paper.docx"].status == "unsupported"
    assert files["2405.00005/empty.pdf"].detected_type == "empty"
    assert all(f.sha256 and len(f.sha256) == 64 for f in files.values())


def test_discover_is_read_only_and_deterministic(dataset: Path) -> None:
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in dataset.rglob("*") if p.is_file()}
    first = discover(dataset)
    second = discover(dataset)
    assert [f.__dict__ for f in first] == [f.__dict__ for f in second]
    after = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in dataset.rglob("*") if p.is_file()}
    assert before == after


def test_config_defaults_hashes_and_versions() -> None:
    cfg = ic.load_ingest_config()
    assert cfg.chunk.target_tokens == 300
    assert cfg.parser_version_tag().startswith(ic.PARSER_VERSION + "+")
    other = ic.load_ingest_config(workers=4)
    assert other.config_hash() == cfg.config_hash()  # runtime-only settings don't count
    changed = ic.load_ingest_config(ocr_enabled=False)
    assert changed.parser_hash() != cfg.parser_hash()
    assert changed.chunker_hash() == cfg.chunker_hash()


def test_config_toml_and_validation(tmp_path: Path) -> None:
    f = tmp_path / "ingest.toml"
    f.write_text("workers = 2\n[chunk]\ntarget_tokens = 250\n[gate]\nmax_garbage_ratio = 0.02\n")
    cfg = ic.load_ingest_config(f)
    assert cfg.workers == 2 and cfg.chunk.target_tokens == 250
    assert cfg.gate.max_garbage_ratio == 0.02
    f.write_text("[chunk]\nbananas = 1\n")
    with pytest.raises(ValueError, match="unknown chunk"):
        ic.load_ingest_config(f)
    f.write_text("[chunk]\ntarget_tokens = 600\n")
    with pytest.raises(ValueError, match="512"):
        ic.load_ingest_config(f)


def test_duplicate_without_identifier_points_to_identified_copy(
    tmp_path: Path, pdf_factory
) -> None:
    root = tmp_path / "papers"
    good = pdf_factory(root / "2401.00001" / "paper.pdf", [[("Same content", 12)]])
    (root / "aaa").mkdir()
    shutil.copy(good, root / "aaa" / "copy.pdf")  # sorts first, but has no identifier
    files = {f.source_path: f for f in discover(root)}
    assert files["2401.00001/paper.pdf"].status == "discovered"
    assert files["aaa/copy.pdf"].status == "duplicate"
    assert files["aaa/copy.pdf"].duplicate_of == "2401.00001/paper.pdf"
