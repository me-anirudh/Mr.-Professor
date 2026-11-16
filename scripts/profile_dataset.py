"""Phase 1 dataset profiling CLI (read-only with respect to the dataset).

Stages write to `<DATA_DIR>/profile/` (git-ignored):

    python scripts/profile_dataset.py inventory     # files, hashes, validity, exact dupes
    python scripts/profile_dataset.py profile       # per-PDF metadata/structure/content/quality
    python scripts/profile_dataset.py profile --only 2212.08073 1606.06565   # subset
    python scripts/profile_dataset.py arxiv         # arXiv registry metadata (cached, rate-limited)
    python scripts/profile_dataset.py duplicates    # near-duplicates, versions, quality flags
    python scripts/profile_dataset.py domain        # topics, terminology, entities, benchmarks
    python scripts/profile_dataset.py report        # docs/DATASET_PROFILE.md + docs/dataset/*
    python scripts/profile_dataset.py all           # every stage implemented so far

Each stage is deterministic for a given dataset, so re-running produces
identical output (apart from `generated_at` timestamps).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from rag_papers.config import Settings, load_settings
from rag_papers.profiling import inventory

STAGES = ["inventory", "profile", "arxiv", "duplicates", "domain", "report"]


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False), "utf-8")


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: ("; ".join(v) if isinstance(v, list) else v) for k, v in row.items()})


def stage_inventory(settings: Settings) -> dict:
    records = inventory.discover(settings.dataset_dir)
    rows = [r.to_dict() for r in records]
    summary = inventory.summarize(records, settings.dataset_dir)
    summary["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    out = settings.profile_dir
    write_json(out / "inventory.json", rows)
    write_csv(out / "inventory.csv", rows, list(rows[0].keys()) if rows else [])
    write_json(out / "inventory_summary.json", summary)
    print(
        f"inventory: {summary['total_files']} files, {summary['valid_pdfs']} valid PDFs, "
        f"{len(summary['exact_duplicate_groups'])} exact-duplicate groups -> {out}"
    )
    return summary


def _profile_one(args: tuple[str, str]) -> tuple[str, dict | None, str | None, str | None]:
    from rag_papers.profiling.pdf_profile import profile_pdf

    path, doc_id = args
    try:
        prof, text = profile_pdf(Path(path), doc_id)
        return doc_id, prof, text, None
    except Exception as exc:  # noqa: BLE001 - record and continue
        return doc_id, None, None, f"{type(exc).__name__}: {exc}"


def stage_profile(settings: Settings, only: list[str] | None = None, workers: int = 0) -> dict:
    from concurrent.futures import ProcessPoolExecutor

    inv_path = settings.profile_dir / "inventory.json"
    if not inv_path.is_file():
        stage_inventory(settings)
    rows = json.loads(inv_path.read_text("utf-8"))
    jobs = [
        (str(settings.dataset_dir / r["rel_path"]), r["arxiv_id"] or r["rel_path"])
        for r in rows
        if r["is_valid_pdf"] and (not only or r["arxiv_id"] in only)
    ]
    doc_dir = settings.profile_dir / "documents"
    text_dir = settings.profile_dir / "text"
    doc_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)
    failures: dict[str, str] = {}
    done = 0
    with ProcessPoolExecutor(max_workers=workers or None) as pool:
        for doc_id, prof, text, err in pool.map(_profile_one, jobs, chunksize=1):
            safe = doc_id.replace("/", "_")
            if err:
                failures[doc_id] = err
                continue
            write_json(doc_dir / f"{safe}.json", prof)
            (text_dir / f"{safe}.txt").write_text(text or "", "utf-8")
            done += 1
    result = {"attempted": len(jobs), "succeeded": done, "failed": failures}
    if not only:
        write_json(settings.profile_dir / "profile_run.json", result)
    print(f"profile: {done}/{len(jobs)} documents profiled, {len(failures)} failures -> {doc_dir}")
    return result


def stage_arxiv(settings: Settings) -> dict:
    from rag_papers.profiling import arxiv_meta

    rows = json.loads((settings.profile_dir / "inventory.json").read_text("utf-8"))
    ids = sorted({r["arxiv_id"] for r in rows if r["arxiv_id"]})
    meta = arxiv_meta.fetch_all(ids, settings.profile_dir / "arxiv_raw")
    missing = [i for i in ids if i not in meta]
    write_json(settings.profile_dir / "arxiv_metadata.json", meta)
    print(f"arxiv: {len(meta)}/{len(ids)} IDs resolved, {len(missing)} not found: {missing}")
    return {"resolved": len(meta), "missing": missing}


def _load_corpus(settings: Settings) -> tuple[dict, dict, dict]:
    docs = {}
    for f in sorted((settings.profile_dir / "documents").glob("*.json")):
        d = json.loads(f.read_text("utf-8"))
        docs[d["doc_id"]] = d
    texts = {i: (settings.profile_dir / "text" / f"{i}.txt").read_text("utf-8") for i in docs}
    reg_path = settings.profile_dir / "arxiv_metadata.json"
    registry = json.loads(reg_path.read_text("utf-8")) if reg_path.is_file() else {}
    return docs, texts, registry


def stage_duplicates(settings: Settings) -> dict:
    from rag_papers.profiling import duplicates as dup

    docs, texts, registry = _load_corpus(settings)
    titles = {
        i: (registry.get(i) or {}).get("title") or d["title_heuristic"] or ""
        for i, d in docs.items()
    }
    inv = json.loads((settings.profile_dir / "inventory_summary.json").read_text("utf-8"))
    result = {
        "exact_duplicate_groups": inv["exact_duplicate_groups"],
        "near_duplicate_pairs": dup.pairwise_near_duplicates(texts, titles),
        "max_overlap_per_doc": dup.max_overlap_per_doc(texts),
        "boilerplate": dup.boilerplate_report(texts),
        "same_arxiv_id_multiple_files": [],
        "quality_flags": {
            i: f for i, d in docs.items() if (f := dup.quality_flags(d, registry.get(i)))
        },
    }
    ids = [d["doc_id"] for d in docs.values()]
    result["same_arxiv_id_multiple_files"] = sorted({i for i in ids if ids.count(i) > 1})
    write_json(settings.profile_dir / "duplicates.json", result)
    print(
        f"duplicates: {len(result['near_duplicate_pairs'])} near-duplicate candidate pairs, "
        f"{len(result['quality_flags'])} documents with quality flags"
    )
    return result


def stage_domain(settings: Settings) -> dict:
    from rag_papers.profiling import domain

    docs, texts, registry = _load_corpus(settings)
    bodies = {i: domain.body_before_references(t) for i, t in texts.items()}
    titles = {i: (registry.get(i) or {}).get("title") or docs[i]["title_heuristic"] for i in docs}
    result = {
        "registry_primary_categories": dict(
            Counter((registry.get(i) or {}).get("primary_category") for i in docs).most_common()
        ),
        "registry_all_categories": dict(
            Counter(
                c for i in docs for c in (registry.get(i) or {}).get("categories", [])
            ).most_common()
        ),
        "model_families": domain.doc_frequency(bodies, domain.MODEL_FAMILIES),
        "organisations": domain.doc_frequency(bodies, domain.ORGANISATIONS),
        "benchmarks_curated": domain.doc_frequency(bodies, domain.BENCHMARKS),
        "benchmarks_auto_candidates": domain.candidate_benchmarks(bodies),
        "methods": domain.doc_frequency(bodies, domain.METHODS),
        "top_phrases": domain.top_phrases(bodies),
        "clusters": domain.cluster(bodies, titles),
    }
    write_json(settings.profile_dir / "domain.json", result)
    print(
        f"domain: k={result['clusters']['chosen_k']} clusters; "
        f"sizes={[c['size'] for c in result['clusters']['clusters']]}"
    )
    return result


def stage_report(settings: Settings) -> dict:
    from rag_papers.config import REPO_ROOT
    from rag_papers.profiling.report import write_reports

    sizes = write_reports(
        settings.profile_dir,
        REPO_ROOT / "docs" / "dataset",
        REPO_ROOT / "docs" / "DATASET_PROFILE.md",
    )
    for path, size in sizes.items():
        print(f"report: {Path(path).relative_to(REPO_ROOT)} ({size:,} bytes)")
    return sizes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=[*STAGES, "all"])
    parser.add_argument("--only", nargs="*", help="restrict 'profile' to these arXiv IDs")
    parser.add_argument("--workers", type=int, default=0, help="process pool size (0 = CPUs)")
    args = parser.parse_args(argv)
    settings = load_settings()
    stages = STAGES if args.stage == "all" else [args.stage]
    for stage in stages:
        if stage == "profile":
            stage_profile(settings, only=args.only, workers=args.workers)
        else:
            globals()[f"stage_{stage}"](settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
