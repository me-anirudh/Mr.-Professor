from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from rag_papers.profiling import inventory as inv


@pytest.fixture()
def dataset(tmp_path: Path, pdf_factory) -> Path:
    root = tmp_path / "papers"
    good = pdf_factory(root / "2101.00001" / "paper.pdf", [[("Hello world", 12)], [("p2", 12)]])
    (root / "2101.00002").mkdir(parents=True)
    shutil.copy(good, root / "2101.00002" / "paper.pdf")  # exact duplicate
    pdf_factory(root / "2202.12345v2" / "paper.pdf", [[("Other", 12)]])
    (root / "2303.00003").mkdir()
    (root / "2303.00003" / "paper.pdf").write_bytes(b"not a pdf at all")  # wrong content
    (root / "2404.00004").mkdir()
    data = good.read_bytes()
    (root / "2404.00004" / "paper.pdf").write_bytes(data[: len(data) // 3])  # truncated
    (root / "notes").mkdir()
    (root / "notes" / "readme.txt").write_text("hi")
    (root / "2505.00005").mkdir()  # empty dir
    return root


def test_parse_arxiv_dir() -> None:
    assert inv.parse_arxiv_dir("1606.06565") == ("1606.06565", None)
    assert inv.parse_arxiv_dir("2202.12345v2") == ("2202.12345", 2)
    assert inv.parse_arxiv_dir("notes") == (None, None)
    assert inv.parse_arxiv_dir("cs/0101001") == (None, None)


def test_detect_type() -> None:
    assert inv.detect_type(b"%PDF-1.5\n...") == "pdf"
    assert inv.detect_type(b"\n\n  %PDF-1.4") == "pdf"
    assert inv.detect_type(b"junk" * 10 + b"%PDF-1.7") == "pdf"
    assert inv.detect_type(b"PK\x03\x04") == "zip"
    assert inv.detect_type(b"hello") == "unknown"


def test_discover_counts_and_validity(dataset: Path) -> None:
    recs = {r.rel_path: r for r in inv.discover(dataset)}
    assert len(recs) == 6  # every file, not just PDFs
    assert recs["2101.00001/paper.pdf"].is_valid_pdf
    assert recs["2101.00001/paper.pdf"].page_count == 2
    assert recs["2202.12345v2/paper.pdf"].arxiv_dir_version == 2
    wrong = recs["2303.00003/paper.pdf"]
    assert wrong.detected_type == "unknown" and not wrong.is_valid_pdf
    assert "no PDF header" in wrong.errors[0]
    assert not recs["2404.00004/paper.pdf"].has_eof_marker
    assert recs["notes/readme.txt"].arxiv_id is None


def test_summary_reports_duplicates_and_structure(dataset: Path) -> None:
    recs = inv.discover(dataset)
    s = inv.summarize(recs, dataset)
    assert s["total_files"] == 6
    assert s["exact_duplicate_groups"] == [["2101.00001/paper.pdf", "2101.00002/paper.pdf"]]
    assert s["empty_subdirs"] == ["2505.00005"]
    assert s["dirs_not_matching_arxiv_id"] == ["notes"]
    assert "2303.00003/paper.pdf" in s["invalid_or_unreadable"]
    assert s["total_bytes"] == sum(r.size_bytes for r in recs)


def test_discover_does_not_modify_dataset(dataset: Path) -> None:
    before = {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in dataset.rglob("*")}
    inv.discover(dataset)
    after = {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in dataset.rglob("*")}
    assert before == after
