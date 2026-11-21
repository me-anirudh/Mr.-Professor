"""Retrieval evaluation against the dev set and the Phase 2 silver set.

Dev set (`eval/retrieval/dev_v1.jsonl`, 90 questions in 12 categories). Relevance comes
from checkable evidence, recorded per question in `judgement`:
- `sql_phrase`: passage-level, a result is relevant if its text contains the phrase;
- `metadata_*`: paper-level, from registry titles/authors/years/categories (and the topic
  set for filtered questions, intersected with the filter in SQL);
- `assistant_title`: paper-level sets chosen from paper titles by the assistant. These are
  not human-labelled and can be incomplete (a relevant paper missing from the set lowers
  measured MRR but cannot raise it);
- `sql_absent`: out-of-scope questions whose key phrases occur nowhere in the corpus.
Silver set: registry title and abstract (first 150 words) of every paper, relevant = that
paper; page 1 is excluded (`min_page = 2`) as in Phase 2 so a paper's own printed abstract
cannot match itself.

Metrics on the final top-k results (k = 10, what generation would receive):
- MRR@10: 1 / rank of the first result from a relevant paper (paper-level questions);
- Recall@10: share of the relevant papers (capped at 10) with at least one result;
- for `sql_phrase`: Hit@1 and P@5 (share of the top 5 results containing the phrase);
- out of scope: share flagged `insufficient` (and in-scope questions flagged, the cost).
"""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from rag_papers.retrieval.types import Filters

DEV_PATH = Path(__file__).resolve().parents[3] / "eval" / "retrieval" / "dev_v1.jsonl"


def load_dev(path: Path = DEV_PATH) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def build_silver(conn) -> list[dict]:
    rows = conn.execute(
        "SELECT arxiv_id, field, value #>> '{}' FROM document_metadata"
        " WHERE source = 'arxiv_registry' AND field IN ('title', 'abstract') ORDER BY 1, 2"
    ).fetchall()
    out = []
    for aid, fld, val in rows:
        text = val if fld == "title" else " ".join(val.split()[:150])
        out.append(
            {
                "id": f"silver-{fld}-{aid}",
                "category": f"silver_{fld}",
                "query": text,
                "filters": {"min_page": 2},
                "relevant_papers": [aid],
                "relevant_phrase": None,
                "judgement": "registry",
            }
        )
    return out


def to_filters(d: dict) -> Filters:
    return Filters(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def run(pipe, queries: list[dict], **overrides) -> list[dict]:
    out = []
    for q in queries:
        t0 = time.perf_counter()
        res = pipe.search(q["query"], to_filters(q["filters"]), **overrides)
        ms = (time.perf_counter() - t0) * 1000
        out.append(
            {
                "id": q["id"],
                "category": q["category"],
                "ms": round(ms, 1),
                "papers": [c.arxiv_id for c in res.candidates],
                "texts": [c.text for c in res.candidates] if q.get("relevant_phrase") else None,
                "insufficient": res.insufficient,
                "top_dense": res.diagnostics.get("top_dense_similarity"),
                "lexical_coverage": res.diagnostics.get("lexical_coverage"),
                "stage_ms": res.timings_ms,
            }
        )
    return out


def score(queries: list[dict], results: list[dict], k: int = 10) -> dict:
    by_id = {q["id"]: q for q in queries}
    per_cat: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        q = by_id[r["id"]]
        m: dict = {"ms": r["ms"], "insufficient": r["insufficient"]}
        if q.get("relevant_phrase"):
            ph = q["relevant_phrase"].lower()
            hits = [ph in t.lower() for t in (r["texts"] or [])[:k]]
            m["hit@1"] = float(bool(hits[:1] and hits[0]))
            m["p@5"] = sum(hits[:5]) / 5
        elif q["relevant_papers"]:
            rel = set(q["relevant_papers"])
            first = next((i for i, p in enumerate(r["papers"][:k], 1) if p in rel), None)
            m["mrr@10"] = 1 / first if first else 0.0
            m["recall@10"] = len(rel & set(r["papers"][:k])) / min(len(rel), k)
            m["hit@1"] = float(first == 1)
        per_cat[r["category"]].append(m)
    summary: dict = {}
    for cat, ms in sorted(per_cat.items()):
        s: dict = {"n": len(ms)}
        for key in ("mrr@10", "recall@10", "hit@1", "p@5"):
            vals = [m[key] for m in ms if key in m]
            if vals:
                s[key] = round(statistics.mean(vals), 4)
        s["insufficient_rate"] = round(statistics.mean(m["insufficient"] for m in ms), 4)
        s["ms_p50"] = round(statistics.median(m["ms"] for m in ms), 1)
        summary[cat] = s
    paper_cats = [c for c in summary if "mrr@10" in summary[c] and not c.startswith("silver")]
    allm = [m for c in paper_cats for m in per_cat[c]]
    if allm:
        summary["_dev_paper_level"] = {
            "n": len(allm),
            "mrr@10": round(statistics.mean(m["mrr@10"] for m in allm), 4),
            "recall@10": round(statistics.mean(m["recall@10"] for m in allm), 4),
        }
    allms = [m["ms"] for ms in per_cat.values() for m in ms]
    summary["_latency"] = {
        "ms_p50": round(statistics.median(allms), 1),
        "ms_p95": round(sorted(allms)[int(0.95 * (len(allms) - 1))], 1),
    }
    return summary
