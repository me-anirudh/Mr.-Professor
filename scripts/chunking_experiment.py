"""Phase 3 experiment: compare chunk sizes / overlaps on a representative subset.

    python scripts/chunking_experiment.py            # -> docs/experiments/CHUNKING_EXPERIMENT.md

Runs extraction → classification → normalisation → structuring once per paper, then chunks
with every configuration in GRID. Reported per configuration:
- size distribution in embedding-model tokens (mean, p50, p95, max) and chunks per paper;
- structural integrity: share of chunks that are a *split* paragraph (lower = fewer academic
  units cut), hard word-splits, chunks over the 512-token model limit once the planned
  `title › section` prefix (measured per chunk) is added;
- silver retrieval sanity check: BM25 over child chunks, registry *title* → paper MRR@10
  (the same verified labels as the Phase 2 benchmark; document level).
Selection rule (fixed before running): smallest split share among configurations with
zero chunks over the 512-token limit (with prefix) and MRR within 0.01 of the best;
ties → the configuration closer to the Phase 2 benchmark window (~330 tokens).
"""

from __future__ import annotations

import json
import statistics
import sys
from dataclasses import replace

from rag_papers.config import REPO_ROOT, load_settings
from rag_papers.evaluation.metrics import dedupe_preserving_order, summarize
from rag_papers.ingest.chunk import TokenCounter, chunk_document
from rag_papers.ingest.classify import classify_blocks
from rag_papers.ingest.config import load_ingest_config
from rag_papers.ingest.discover import discover
from rag_papers.ingest.extract import extract_pdf
from rag_papers.ingest.normalize import normalize_document
from rag_papers.ingest.structure import build_structure

# One paper per risk factor from the Phase 1 profile + typical papers.
SUBSET = [
    "2305.18290",
    "2201.11927",
    "2610.00327",
    "2410.15236",
    "2412.04984",
    "2503.04746",
    "2209.10652",
    "2610.01995",
    "1606.06565",
    "2212.08073",
    "1706.03741",
    "2310.01405",
    "2406.13352",
    "2506.07736",
    "2602.21012",
    "2504.16417",
    "2512.18311",
    "2505.24313",
    "2610.00839",
    "2511.19863",
]
GRID = [(200, 280, 0), (200, 280, 1), (300, 400, 0), (300, 400, 1), (400, 480, 0), (400, 480, 1)]
MODEL_LIMIT = 512


def main() -> int:
    s = load_settings()
    base = load_ingest_config()
    srcs = {f.document_id: f for f in discover(s.dataset_dir)}
    registry = json.loads((s.profile_dir / "arxiv_metadata.json").read_text("utf-8"))
    count = TokenCounter(base.chunk.tokenizer)
    docs = []
    for doc_id in SUBSET:
        d = extract_pdf(srcs[doc_id], base)
        c = classify_blocks(d)
        normalize_document(d)
        build_structure(d, c["body_font_size"])
        docs.append(d)
        print("prepared", doc_id, flush=True)
    rows = []
    for target, mx, overlap in GRID:
        cfg = replace(base.chunk, target_tokens=target, max_tokens=mx, overlap_sentences=overlap)
        chunks = []
        for d in docs:
            chunk_document(d, cfg, count)
            title = registry.get(d.source.document_id, {}).get("title", "")
            for ch in d.chunks:
                if ch.chunk_type != "parent":
                    prefix_tokens = count(f"{title} › {ch.section_path}")
                    chunks.append((d.source.document_id, ch, prefix_tokens))
        sizes = [c.token_count for _, c, _ in chunks]
        split = sum(1 for _, c, _ in chunks if c.metadata.get("split_parts", 1) > 1)
        over = sum(1 for _, c, p in chunks if c.token_count + p + 2 > MODEL_LIMIT)
        mrr = _bm25_title_mrr(chunks, registry)
        rows.append(
            {
                "target": target,
                "max": mx,
                "overlap": overlap,
                "chunks": len(chunks),
                "per_paper": round(len(chunks) / len(docs), 1),
                "mean": round(statistics.mean(sizes), 1),
                "p50": statistics.median(sizes),
                "p95": sorted(sizes)[int(0.95 * len(sizes)) - 1],
                "max_tokens": max(sizes),
                "split_share": round(split / len(chunks), 4),
                "over_limit_with_prefix": over,
                "title_mrr@10": mrr,
            }
        )
        print(rows[-1], flush=True)
    best_mrr = max(r["title_mrr@10"] for r in rows)
    ok = [
        r for r in rows if r["over_limit_with_prefix"] == 0 and r["title_mrr@10"] >= best_mrr - 0.01
    ]
    chosen = min(ok, key=lambda r: (r["split_share"], abs(r["mean"] - 330))) if ok else None
    _write_report(rows, chosen, len(docs), count.name)
    print("chosen:", chosen)
    return 0


def _bm25_title_mrr(chunks, registry) -> float:
    import bm25s
    import Stemmer

    stem = Stemmer.Stemmer("english")
    texts = [c.text for _, c, _ in chunks]
    ids = [d for d, _, _ in chunks]
    retr = bm25s.BM25()
    retr.index(
        bm25s.tokenize(texts, stopwords="en", stemmer=stem, show_progress=False),
        show_progress=False,
    )
    per_q = []
    for doc_id in sorted(set(ids)):
        q = registry.get(doc_id, {}).get("title")
        if not q:
            continue
        res, _ = retr.retrieve(
            bm25s.tokenize([q], stopwords="en", stemmer=stem, show_progress=False),
            k=min(100, len(texts)),
            show_progress=False,
        )
        ranking = dedupe_preserving_order(ids[int(i)] for i in res[0])
        per_q.append({"ranking": ranking, "relevant": {doc_id}})
    return summarize(per_q)["mrr@10"]


def _write_report(rows, chosen, n_docs, tokenizer) -> None:
    out = REPO_ROOT / "docs" / "experiments" / "CHUNKING_EXPERIMENT.md"
    head = [
        "target",
        "max",
        "overlap",
        "chunks",
        "per_paper",
        "mean",
        "p50",
        "p95",
        "max_tokens",
        "split_share",
        "over_limit_with_prefix",
        "title_mrr@10",
    ]
    lines = [
        "# Chunking Experiment (Phase 3)\n",
        "> Generated by `scripts/chunking_experiment.py`. Do not edit by hand.\n",
        f"{n_docs} representative papers (one per Phase 1 risk factor plus typical papers), "
        f"chunked with the structure-aware parent–child chunker. Token counts use `{tokenizer}`"
        " (the embedding model's tokenizer). `split_share` = share of child chunks that are a "
        "piece of a paragraph split at sentence boundaries. `over_limit_with_prefix` = chunks "
        "that would exceed the 512-token model limit after adding the planned "
        "`title › section path` prefix. `title_mrr@10` = BM25 over child chunks, registry "
        "title → paper (silver, document level).\n",
        "Selection rule (fixed before running): zero chunks over the limit, MRR within 0.01 of "
        "the best, then the lowest split share; ties → mean closest to ~330 tokens.\n",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    lines += ["| " + " | ".join(str(r[h]) for h in head) + " |" for r in rows]
    lines.append("")
    lines.append(
        f"**Chosen:** target {chosen['target']}, max {chosen['max']}, overlap "
        f"{chosen['overlap']} sentence(s).\n"
        if chosen
        else "**No configuration met the rule.**\n"
    )
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
