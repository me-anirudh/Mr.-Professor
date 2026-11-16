"""End-to-end report generation on a synthetic corpus: consistency and determinism."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from rag_papers.profiling import domain, report
from rag_papers.profiling import duplicates as dup
from rag_papers.profiling import inventory as inv
from rag_papers.profiling.pdf_profile import profile_pdf

TOPICS = ["reward hacking policy", "jailbreak prompt attack", "sparse autoencoder feature"]


@pytest.fixture()
def built(tmp_path: Path, pdf_factory) -> dict:
    dataset = tmp_path / "papers"
    for n in range(9):
        topic = TOPICS[n % 3]
        body = [
            (f"{topic} sentence {j} about {topic} and evaluation results.", 10) for j in range(12)
        ]
        pdf_factory(
            dataset / f"2401.0000{n}" / "paper.pdf",
            [
                [
                    (f"arXiv:2401.0000{n}v1  [cs.LG]  1 Jan 2024", 8),
                    (f"A Study of {topic.title()} Number {n}", 18),
                    ("Abstract", 12),
                    (f"We study {topic} in depth and report findings for case {n}. " * 3, 10),
                    ("1 Introduction", 12),
                    *body,
                ],
                [
                    ("2 Conclusion", 12),
                    *body,
                    ("References", 12),
                    *[(f"[{k}] Author {k}. Title. 2020.", 9) for k in range(1, 7)],
                ],
            ],
        )
    profile_dir = tmp_path / "data" / "profile"
    (profile_dir / "documents").mkdir(parents=True)
    (profile_dir / "text").mkdir()
    records = inv.discover(dataset)
    (profile_dir / "inventory.json").write_text(json.dumps([r.to_dict() for r in records]))
    (profile_dir / "inventory_summary.json").write_text(json.dumps(inv.summarize(records, dataset)))
    texts, profiles = {}, {}
    for r in records:
        prof, text = profile_pdf(dataset / r.rel_path, r.arxiv_id)
        (profile_dir / "documents" / f"{r.arxiv_id}.json").write_text(json.dumps(prof))
        (profile_dir / "text" / f"{r.arxiv_id}.txt").write_text(text, encoding="utf-8")
        texts[r.arxiv_id], profiles[r.arxiv_id] = text, prof
    (profile_dir / "profile_run.json").write_text(
        json.dumps({"attempted": 9, "succeeded": 9, "failed": {}})
    )
    titles = {i: p["title_heuristic"] for i, p in profiles.items()}
    (profile_dir / "duplicates.json").write_text(
        json.dumps(
            {
                "exact_duplicate_groups": [],
                "near_duplicate_pairs": dup.pairwise_near_duplicates(texts, titles),
                "max_overlap_per_doc": dup.max_overlap_per_doc(texts),
                "boilerplate": dup.boilerplate_report(texts),
                "same_arxiv_id_multiple_files": [],
                "quality_flags": {
                    i: f for i, p in profiles.items() if (f := dup.quality_flags(p, None))
                },
            }
        )
    )
    (profile_dir / "domain.json").write_text(
        json.dumps(
            {
                "registry_primary_categories": {},
                "registry_all_categories": {},
                "methods": domain.doc_frequency(texts, domain.METHODS),
                "model_families": [],
                "organisations": [],
                "benchmarks_curated": [],
                "top_phrases": [],
                "clusters": domain.cluster(texts, titles, k_range=range(2, 5)),
            }
        )
    )
    out_dir, md = tmp_path / "docs" / "dataset", tmp_path / "docs" / "DATASET_PROFILE.md"
    sizes = report.write_reports(profile_dir, out_dir, md)
    return {"profile_dir": profile_dir, "out_dir": out_dir, "md": md, "sizes": sizes}


def test_reports_are_consistent(built: dict) -> None:
    out = built["out_dir"]
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    with (out / "inventory.csv").open(encoding="utf-8") as fh:
        inv_rows = list(csv.DictReader(fh))
    with (out / "extraction_quality.csv").open(encoding="utf-8") as fh:
        q_rows = list(csv.DictReader(fh))
    summary = json.loads((out / "corpus_summary.json").read_text("utf-8"))
    ids = sorted(m["doc_id"] for m in manifest)
    assert len(ids) == 9 == summary["documents_profiled"] == summary["files"]
    assert ids == sorted(r["arxiv_id"] for r in inv_rows) == sorted(r["doc_id"] for r in q_rows)
    assert {m["sha256"] for m in manifest} == {r["sha256"] for r in inv_rows}
    assert summary["total_pages"] == sum(m["pages"] for m in manifest)
    assert all(m["registry_title"] is None for m in manifest)  # no registry: recorded as missing
    assert all(m["heuristic_title"].startswith("A Study of") for m in manifest)


def test_markdown_has_all_required_sections(built: dict) -> None:
    text = built["md"].read_text("utf-8")
    for n, name in enumerate(
        [
            "Dataset overview",
            "Document inventory",
            "File type distribution",
            "Metadata coverage",
            "Document length distribution",
            "Page distribution",
            "Extraction quality",
            "Scanned document distribution",
            "Duplicate analysis",
            "Research domain distribution",
            "Important document structures",
            "Parsing challenges",
            "Recommendations",
        ],
        start=1,
    ):
        assert f"## {n}. {name}" in text


def test_reports_are_deterministic_and_small(built: dict) -> None:
    before = {p: Path(p).read_bytes() for p in built["sizes"]}
    report.write_reports(built["profile_dir"], built["out_dir"], built["md"])
    assert before == {p: Path(p).read_bytes() for p in built["sizes"]}
    assert all(size < 1_000_000 for size in built["sizes"].values())


def test_reports_contain_no_full_text(built: dict) -> None:
    body_sentence = "sentence 5 about"
    for p in built["sizes"]:
        assert body_sentence not in Path(p).read_text("utf-8")
