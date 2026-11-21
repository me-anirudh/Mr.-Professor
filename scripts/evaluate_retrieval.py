"""Evaluate retrieval configurations on the dev set and the silver set.

    HF_HUB_OFFLINE=1 python scripts/evaluate_retrieval.py run --sets dev silver \
        --configs dense bm25 hybrid_rrf ...        # appends to the results JSON
    python scripts/evaluate_retrieval.py report     # -> docs/experiments/RETRIEVAL_EVALUATION.md

Per-query results go to DATA_DIR/eval/retrieval/<set>/<config>.json (git-ignored); the
summary (metrics per category) to docs/experiments/retrieval_evaluation.json. Every
configuration is a set of RetrievalConfig overrides over the same engine; k = 10 final
results, 50 candidates per retriever, no context expansion (it does not change ranking).
"""

from __future__ import annotations

import argparse
import json
import sys

from rag_papers.config import REPO_ROOT, load_service_settings, load_settings
from rag_papers.db.connection import connect
from rag_papers.evaluation.retrieval_eval import build_silver, load_dev, run, score
from rag_papers.retrieval.config import load_retrieval_config
from rag_papers.retrieval.pipeline import RetrievalPipeline

H = ("dense", "bm25")
CONFIGS: dict[str, dict] = {
    "dense": {"retrievers": ("dense",), "fusion": "none"},
    "bm25": {"retrievers": ("bm25",), "fusion": "none"},
    "bm25_nostem": {"retrievers": ("bm25",), "fusion": "none", "bm25_stemming": False},
    "bm25_notitle": {"retrievers": ("bm25",), "fusion": "none", "bm25_include_title": False},
    "fts": {"retrievers": ("fts",), "fusion": "none"},
    "hybrid_rrf": {"retrievers": H, "fusion": "rrf"},
    "hybrid_rrf_k20": {"retrievers": H, "fusion": "rrf", "rrf_k": 20},
    "hybrid_rrf_dense_x2": {"retrievers": H, "fusion": "rrf", "weights": (2.0, 1.0)},
    "hybrid_rrf_bm25_x2": {"retrievers": H, "fusion": "rrf", "weights": (1.0, 2.0)},
    "hybrid_normalized": {"retrievers": H, "fusion": "normalized"},
    "hybrid_dense_fts": {"retrievers": ("dense", "fts"), "fusion": "rrf"},
    "hybrid_no_dedupe": {"retrievers": H, "dedupe": False},
    "hybrid_cap2": {"retrievers": H, "max_per_paper": 2},
    "hybrid_cap3": {"retrievers": H, "max_per_paper": 3},
    "hybrid_with_appendix_refs": {"retrievers": H, "default_exclude_chunk_types": ("template",)},
    "hybrid_keep_appendix": {
        "retrievers": H,
        "default_exclude_chunk_types": ("reference", "template"),
    },
    "hybrid_keep_appendix_cap2": {
        "retrievers": H,
        "default_exclude_chunk_types": ("reference", "template"),
        "max_per_paper": 2,
    },
    "hybrid_keep_appendix_cap2_bm25_x2": {
        "retrievers": H,
        "default_exclude_chunk_types": ("reference", "template"),
        "max_per_paper": 2,
        "weights": (1.0, 2.0),
    },
    "hybrid_acronyms": {"retrievers": H, "expand_acronyms": True},
    "hybrid_decompose": {"retrievers": H, "decompose": True},
    "hybrid_rerank_minilm": {
        "retrievers": H,
        "rerank_model": "cross-encoder/ms-marco-MiniLM-L6-v2",
    },
    "hybrid_rerank_bge": {"retrievers": H, "rerank_model": "BAAI/bge-reranker-base"},
}
BASE = {"k": 10, "dense_k": 50, "lexical_k": 50, "context": "none"}
SUMMARY = REPO_ROOT / "docs" / "experiments" / "retrieval_evaluation.json"
REPORT = REPO_ROOT / "docs" / "experiments" / "RETRIEVAL_EVALUATION.md"


def _load_summary() -> dict:
    return json.loads(SUMMARY.read_text("utf-8")) if SUMMARY.exists() else {}


def cmd_run(a) -> int:
    settings = load_settings()
    out_root = settings.data_dir / "eval" / "retrieval"
    conn = connect(load_service_settings().database_url)
    conn.autocommit = True
    summary = _load_summary()
    with conn:
        pipe = RetrievalPipeline(conn, cache_root=settings.data_dir / "retrieval" / "bm25")
        sets = {"dev": load_dev()} if "dev" in a.sets else {}
        if "silver" in a.sets:
            sets["silver"] = build_silver(conn)
        for name in a.configs:
            overrides = {**BASE, **CONFIGS[name], **(json.loads(a.extra) if a.extra else {})}
            pipe.warm_up(load_retrieval_config(pipe.cfg, **overrides))
            for set_name, queries in sets.items():
                if pipe._dense is not None:  # honest latency: no reuse of earlier encodings
                    pipe._dense._memo.clear()
                results = run(pipe, queries, **overrides)
                (out_root / set_name).mkdir(parents=True, exist_ok=True)
                (out_root / set_name / f"{name}.json").write_text(json.dumps(results), "utf-8")
                s = score(queries, results)
                summary.setdefault(set_name, {})[name] = {
                    "overrides": {
                        k: list(v) if isinstance(v, tuple) else v for k, v in overrides.items()
                    },
                    "metrics": s,
                }
                SUMMARY.write_text(json.dumps(summary, indent=1) + "\n", "utf-8")
                head = s.get("_dev_paper_level") or {
                    k: v for k, v in s.items() if k.startswith("silver")
                }
                print(
                    f"{set_name:6} {name:28} {json.dumps(head)} latency={s['_latency']}", flush=True
                )
    return 0


DEV_COLS = [
    "exact_phrase",
    "title",
    "author",
    "method",
    "conceptual",
    "paraphrase",
    "multi_concept",
    "comparison",
    "limitation",
    "results",
    "filtered",
]


def cmd_report(_a) -> int:
    s = _load_summary()
    L = [
        "# Retrieval Evaluation (Phase 5)",
        "",
        "> Generated by `python scripts/evaluate_retrieval.py report` from "
        "`retrieval_evaluation.json`. Interpretation and decisions: Decisions.md "
        "(Phase 5 entries) and PROJECT_STATE.md.",
        "",
        "Setup: active embedding set (bge-small, 384-d), BM25 (`research/v1` tokenizer), "
        "28,000 child chunks of 212 papers; k = 10 final results, 50 candidates per "
        "retriever. Runs used the pre-evaluation defaults unless a config overrides them: "
        "exclusions reference + appendix + template, no per-paper cap, insufficient-evidence "
        "thresholds 0 (so `oos flagged` is 0 everywhere; see the last section). The adopted "
        "defaults correspond to `hybrid_keep_appendix_cap2`. Metrics are defined in "
        "`src/rag_papers/evaluation/retrieval_eval.py`. FTS (`plainto_tsquery`, OR-ed terms) "
        "is very slow on 150-word abstract queries (p50 ~36 s).",
        "",
    ]
    dev = s.get("dev", {})
    if dev:
        L += [
            "## Dev set (90 questions)",
            "",
            "Paper-level MRR@10 per category; `exact_phrase` shows P@5 (share of the top 5 "
            "results containing the phrase). `oos flagged` = out-of-scope questions flagged "
            "insufficient; `in-scope flagged` = paraphrase/conceptual/method questions "
            "wrongly flagged.",
            "",
        ]
        hdr = (
            ["Config", "All MRR", "All R@10"]
            + [c.replace("_", " ") for c in DEV_COLS]
            + ["oos flagged", "p50 ms", "p95 ms"]
        )
        L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        for name, r in dev.items():
            m = r["metrics"]
            allp = m.get("_dev_paper_level", {})
            row = [name, allp.get("mrr@10", ""), allp.get("recall@10", "")]
            for c in DEV_COLS:
                cm = m.get(c, {})
                row.append(cm.get("p@5", cm.get("mrr@10", "")))
            row += [
                m.get("out_of_scope", {}).get("insufficient_rate", ""),
                m["_latency"]["ms_p50"],
                m["_latency"]["ms_p95"],
            ]
            L.append("| " + " | ".join(str(x) for x in row) + " |")
        L += [
            "",
            "Recall@10 (share of relevant papers among the 10 results) for multi-paper categories:",
            "",
            "| Config | conceptual | comparison | limitation | filtered | paraphrase |",
            "|---|---|---|---|---|---|",
        ]
        for name, r in dev.items():
            m = r["metrics"]
            L.append(
                f"| {name} | "
                + " | ".join(
                    str(m.get(c, {}).get("recall@10", ""))
                    for c in ("conceptual", "comparison", "limitation", "filtered", "paraphrase")
                )
                + " |"
            )
    sil = s.get("silver", {})
    if sil:
        L += [
            "",
            "## Silver set (Phase 2 reproduction: 212 titles + 212 abstracts)",
            "",
            "Relevant = the source paper; page 1 excluded. Phase 2 reference (different "
            "chunking, ≤ 6 windows per paper): BM25 mean MRR@10 0.939, bge-small 0.852, "
            "RRF hybrid 0.915.",
            "",
            "| Config | Title MRR@10 | Title R@1 | Abstract MRR@10 | Abstract R@1 | Mean MRR@10 |"
            " p50 ms |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, r in sil.items():
            m = r["metrics"]
            t, ab = m.get("silver_title", {}), m.get("silver_abstract", {})
            mean = round((t.get("mrr@10", 0) + ab.get("mrr@10", 0)) / 2, 4)
            L.append(
                f"| {name} | {t.get('mrr@10')} | {t.get('hit@1')} | {ab.get('mrr@10')} | "
                f"{ab.get('hit@1')} | {mean} | {m['_latency']['ms_p50']} |"
            )
    lat = s.get("pipeline_latency")
    if lat:
        L += [
            "",
            "## Full-pipeline latency (defaults, including encoding and context expansion)",
            "",
            f"{lat['config']} on {lat['set']}; hardware: {lat['hardware']}. Component "
            f"loading (`warm_up`, once per process): {lat['warm_up_s']} s.",
            "",
            f"Total p50 {lat['total_ms_p50']} ms, p95 {lat['total_ms_p95']} ms. Stage p50 (ms):",
            "",
            "| " + " | ".join(lat["stage_ms_p50"]) + " |",
            "|" + "---|" * len(lat["stage_ms_p50"]),
            "| " + " | ".join(str(v) for v in lat["stage_ms_p50"].values()) + " |",
        ]
    cal = s.get("calibration")
    if cal:
        L += [
            "",
            "## Insufficient-evidence heuristic",
            "",
            f"Rule: {cal['rule']}. Dev out-of-scope flagged {cal['dev_out_of_scope_flagged']}, "
            f"in-scope flagged {cal['dev_in_scope_flagged']}, silver flagged "
            f"{cal['silver_flagged']}. {cal['note']}.",
        ]
    REPORT.write_text("\n".join(L) + "\n", "utf-8")
    print(f"wrote {REPORT}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--sets", nargs="+", default=["dev"], choices=["dev", "silver"])
    r.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    r.add_argument("--extra", help="JSON overrides applied to every config")
    r.set_defaults(fn=cmd_run)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
