"""Retrieval CLI.

    python -m rag_papers.retrieval search "question" [--k N] [filters] [options] [--explain]
                                                      [--json]

Filters: --arxiv-id ID... --title TEXT --author NAME... --year-from Y --year-to Y --doi DOI
         --domain CAT... --category CAT... --keyword KW... --section-type T...
         --section TEXT --chunk-type T... --include-excluded
Options: --retrievers dense,bm25 --fusion rrf|normalized|none --rerank MODEL
         --context none|neighbors|parent --max-per-paper N (0 = no cap)
         --expand-acronyms --decompose
`--explain` prints each stage's ranked list with raw scores; passage text is truncated.
Uses DATABASE_URL / DATA_DIR from .env; set HF_HUB_OFFLINE=1 to load models from cache.
"""

from __future__ import annotations

import argparse
import json
import sys

from rag_papers.config import load_service_settings, load_settings
from rag_papers.db.connection import connect
from rag_papers.retrieval.pipeline import RetrievalPipeline
from rag_papers.retrieval.types import Filters


def build_filters(a) -> Filters:
    return Filters(
        arxiv_ids=tuple(a.arxiv_id or ()),
        title=a.title,
        authors=tuple(a.author or ()),
        year_from=a.year_from,
        year_to=a.year_to,
        doi=a.doi,
        research_domains=tuple(a.domain or ()),
        categories=tuple(a.category or ()),
        keywords=tuple(a.keyword or ()),
        section_types=tuple(a.section_type or ()),
        section_path=a.section,
        chunk_types=tuple(a.chunk_type or ()),
        exclude_chunk_types=() if a.include_excluded else None,
    )


def _snippet(text: str, n: int = 160) -> str:
    t = " ".join(text.split())
    return t if len(t) <= n else t[: n - 1] + "…"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rag_papers.retrieval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("question")
    s.add_argument("--k", type=int)
    for name in (
        "arxiv-id",
        "author",
        "domain",
        "category",
        "keyword",
        "section-type",
        "chunk-type",
    ):
        s.add_argument(f"--{name}", nargs="+")
    for name in ("title", "doi", "section"):
        s.add_argument(f"--{name}")
    s.add_argument("--year-from", type=int)
    s.add_argument("--year-to", type=int)
    s.add_argument(
        "--include-excluded",
        action="store_true",
        help="also search references/appendix/template chunks",
    )
    s.add_argument("--retrievers")
    s.add_argument("--fusion")
    s.add_argument("--rerank")
    s.add_argument("--context")
    s.add_argument("--max-per-paper", type=int, help="default 2; 0 = no cap")
    s.add_argument("--expand-acronyms", action="store_true", default=None)
    s.add_argument("--decompose", action="store_true", default=None)
    s.add_argument("--explain", action="store_true")
    s.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    conn = connect(load_service_settings().database_url)
    conn.autocommit = True
    with conn:
        pipe = RetrievalPipeline(conn, cache_root=load_settings().data_dir / "retrieval" / "bm25")
        res = pipe.search(
            a.question,
            build_filters(a),
            k=a.k,
            retrievers=tuple(a.retrievers.split(",")) if a.retrievers else None,
            fusion=a.fusion,
            rerank_model=a.rerank,
            context=a.context,
            max_per_paper=a.max_per_paper,
            expand_acronyms=a.expand_acronyms,
            decompose=a.decompose,
        )
        if a.json:
            print(
                json.dumps(
                    {
                        "query": {
                            "text": res.query.text,
                            "search": res.query.search,
                            "lexical": res.query.lexical,
                            "intent": res.query.intent,
                            "sub_queries": res.query.sub_queries,
                            "notes": res.query.notes,
                        },
                        "insufficient": res.insufficient,
                        "diagnostics": res.diagnostics,
                        "timings_ms": res.timings_ms,
                        "results": [
                            {
                                **c.provenance(),
                                "rank": c.final_rank,
                                "ranks": c.ranks,
                                "scores": c.scores,
                                "text": c.text,
                                "duplicates": c.duplicates,
                                "context": c.context,
                            }
                            for c in res.candidates
                        ],
                    },
                    indent=1,
                    default=str,
                )
            )
            return 0
        q = res.query
        print(f"intent: {q.intent}   filters: {q.filters}")
        for n in q.notes:
            print(f"  note: {n}")
        print(f"diagnostics: {res.diagnostics}")
        print(f"timings (ms): {res.timings_ms}")
        if res.insufficient:
            print("!! insufficient evidence: the corpus may not answer this question")
        if a.explain:
            for stage, lst in res.stages.items():
                print(f"\n[{stage}] top {min(10, len(lst))} of {len(lst)}")
                for sc in lst[:10]:
                    print(f"  {sc.rank:>3}. chunk {sc.chunk_id}  score {sc.score:.4f}")
        print()
        for c in res.candidates:
            pages = f"p{c.page_start}" + (f"-{c.page_end}" if c.page_end != c.page_start else "")
            print(f"{c.final_rank:>2}. [{c.arxiv_id}] {c.title}")
            print(f"    {c.section_path} | {pages} | {c.chunk_type} | chunk {c.chunk_id}")
            print(
                f"    ranks {c.ranks}  scores { ({k: round(v, 4) for k, v in c.scores.items()}) }"
            )
            print(f"    {_snippet(c.text)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
