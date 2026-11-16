"""Integrity of committed reports in docs/dataset/, and against the dataset when present."""

from __future__ import annotations

import csv
import hashlib
import json

import pytest

from rag_papers.config import REPO_ROOT, SettingsError, load_settings

DOCS = REPO_ROOT / "docs" / "dataset"
pytestmark = pytest.mark.skipif(not (DOCS / "manifest.json").is_file(), reason="no reports")


def _csv(name: str) -> list[dict]:
    with (DOCS / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def reports() -> dict:
    return {
        "manifest": json.loads((DOCS / "manifest.json").read_text("utf-8")),
        "inventory": _csv("inventory.csv"),
        "quality": _csv("extraction_quality.csv"),
        "summary": json.loads((DOCS / "corpus_summary.json").read_text("utf-8")),
    }


def test_ids_and_counts_agree(reports: dict) -> None:
    m_ids = sorted(r["doc_id"] for r in reports["manifest"])
    assert m_ids == sorted(r["arxiv_id"] for r in reports["inventory"])
    assert m_ids == sorted(r["doc_id"] for r in reports["quality"])
    assert len(set(m_ids)) == len(m_ids)
    s = reports["summary"]
    assert s["files"] == len(reports["inventory"]) == s["documents_profiled"]
    assert s["valid_pdfs"] == sum(r["is_valid_pdf"] == "True" for r in reports["inventory"])
    assert s["profile_failures"] == 0
    assert s["total_pages"] == sum(r["pages"] for r in reports["manifest"])


def test_hashes_and_sizes_agree(reports: dict) -> None:
    inv = {r["arxiv_id"]: r for r in reports["inventory"]}
    for m in reports["manifest"]:
        assert m["sha256"] == inv[m["doc_id"]]["sha256"]
        assert m["size_bytes"] == int(inv[m["doc_id"]]["size_bytes"])
    assert reports["summary"]["total_bytes"] == sum(m["size_bytes"] for m in reports["manifest"])


def test_provenance_prefixes_and_snippets(reports: dict) -> None:
    allowed = (
        "doc_id",
        "file",
        "sha256",
        "size_bytes",
        "pages",
        "pdf_class",
        "quality_flags",
        "registry_",
        "pdf_",
        "heuristic_",
        "inferred_",
    )
    for m in reports["manifest"]:
        assert all(k.startswith(allowed) for k in m)
        snip = m["registry_abstract_snippet"]
        assert snip is None or len(snip) <= 201


def test_reports_match_dataset_on_disk(reports: dict) -> None:
    try:
        settings = load_settings()
    except SettingsError:
        pytest.skip("DATASET_DIR not configured")
    files = sorted(p for p in settings.dataset_dir.rglob("*") if p.is_file())
    assert len(files) == len(reports["inventory"])
    inv = {r["rel_path"]: r for r in reports["inventory"]}
    for p in files:
        rel = p.relative_to(settings.dataset_dir).as_posix()
        assert p.stat().st_size == int(inv[rel]["size_bytes"])
    for p in files[:: max(1, len(files) // 5)]:  # spot-check hashes of ~5 files
        rel = p.relative_to(settings.dataset_dir).as_posix()
        assert hashlib.sha256(p.read_bytes()).hexdigest() == inv[rel]["sha256"]
