"""Phase 2 experiment: measure candidate lexical/dense/hybrid retrievers and rerankers.

Evidence for technology selection only -- this is NOT the production retrieval pipeline.

Silver evaluation (verified labels, no hand-labelling): queries are the arXiv *registry*
title and abstract of each paper; the relevant document is that paper. To avoid trivial
matches, indexed text excludes page 1 (where the abstract is printed) and everything after
the last bibliography heading. Chunks are fixed 250-word windows (max 6 per paper, evenly
spread, so the 0.6B model finishes in under an hour on this CPU). A document's rank is the
rank of its best chunk. Rerankers can be scored on a deterministic query subset (--limit).

Known bias: registry abstracts share vocabulary with the paper body, which favours lexical
retrieval; title queries are short keyword queries. Neither replaces a hand-made gold set
(Phase 3/4 deliverable).

Selection rules, fixed BEFORE the results were seen (2026-11-17):
- Embedding: highest mean MRR@10 (title, abstract) of the BM25+model RRF hybrid; a model is
  disqualified if its estimated full-corpus embedding time exceeds 3 h or its median query
  encoding latency exceeds 300 ms; within 0.005 MRR prefer the smaller/faster model.
- Reranker: core only if it improves mean MRR@10 over the fused base ranking by >= 0.01 on
  the evaluated subset with median latency <= 1500 ms per query (30 candidates); otherwise
  reranking is classified as an experiment, not a core stage.
Full-corpus chunk count for the time estimate: 3,267,719 words / 250 words per chunk.

    python scripts/benchmark_retrieval.py bm25       # lexical baseline (run first)
    python scripts/benchmark_retrieval.py dense      # dense models + RRF hybrids
    python scripts/benchmark_retrieval.py rerank     # cross-encoders on the best hybrid
    # outputs: data/profile/retrieval_bench/{results.json,rankings/}
"""

from __future__ import annotations

import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from rag_papers.config import load_settings
from rag_papers.evaluation.metrics import dedupe_preserving_order, rrf, summarize
from rag_papers.profiling.domain import body_before_references

WINDOW = 250
MAX_CHUNKS = 6
TOP_CHUNKS = 100
RERANK_DEPTH = 30

DENSE = {
    "BAAI/bge-small-en-v1.5": {
        "query_prefix": "Represent this sentence for searching relevant passages: "
    },
    "BAAI/bge-base-en-v1.5": {
        "query_prefix": "Represent this sentence for searching relevant passages: "
    },
    "Qwen/Qwen3-Embedding-0.6B": {"prompt_name": "query"},
}
RERANKERS = ["cross-encoder/ms-marco-MiniLM-L6-v2", "BAAI/bge-reranker-base"]


def build_corpus(text_dir: Path, ids: list[str]) -> tuple[list[str], list[str]]:
    chunk_text, chunk_doc = [], []
    for doc_id in ids:
        raw = (text_dir / f"{doc_id}.txt").read_text("utf-8")
        body = re.split(r"<<<PAGE 2>>>", raw, maxsplit=1)
        body = body_before_references(body[1] if len(body) > 1 else "")
        words = body.split()
        windows = [" ".join(words[i : i + WINDOW]) for i in range(0, len(words), WINDOW)]
        windows = [w for w in windows if len(w.split()) >= 50]
        if len(windows) > MAX_CHUNKS:
            idx = np.linspace(0, len(windows) - 1, MAX_CHUNKS).round().astype(int)
            windows = [windows[i] for i in sorted(set(idx))]
        chunk_text += windows
        chunk_doc += [doc_id] * len(windows)
    return chunk_text, chunk_doc


def doc_ranking(chunk_ranking: list[int], chunk_doc: list[str]) -> list[str]:
    return dedupe_preserving_order(chunk_doc[i] for i in chunk_ranking)


def evaluate(chunk_rankings: dict[str, list[list[int]]], queries: dict, chunk_doc) -> dict:
    out = {}
    for qset, qs in queries.items():
        per_q = [
            {"ranking": doc_ranking(r, chunk_doc), "relevant": {q["doc"]}}
            for r, q in zip(chunk_rankings[qset], qs, strict=True)
        ]
        out[qset] = summarize(per_q)
    return out


def model_meta(model_id: str) -> dict:
    meta: dict = {"model": model_id}
    try:
        from huggingface_hub import model_info

        info = model_info(model_id)
        meta["license"] = (info.card_data or {}).get("license") if info.card_data else None
        meta["sha"] = info.sha
    except Exception as exc:  # noqa: BLE001 - metadata is best-effort
        meta["license_error"] = type(exc).__name__
    return meta


def run_bm25(chunk_text, queries):
    import bm25s
    import Stemmer

    stemmer = Stemmer.Stemmer("english")
    t0 = time.perf_counter()
    retriever = bm25s.BM25()
    retriever.index(
        bm25s.tokenize(chunk_text, stopwords="en", stemmer=stemmer, show_progress=False),
        show_progress=False,
    )
    index_s = time.perf_counter() - t0
    rankings, lat = {}, []
    for qset, qs in queries.items():
        rankings[qset] = []
        for q in qs:
            t = time.perf_counter()
            res, _ = retriever.retrieve(
                bm25s.tokenize([q["text"]], stopwords="en", stemmer=stemmer, show_progress=False),
                k=min(TOP_CHUNKS, len(chunk_text)),
                show_progress=False,
            )
            lat.append(time.perf_counter() - t)
            rankings[qset].append([int(i) for i in res[0]])
    return rankings, {
        "index_seconds": round(index_s, 3),
        "query_ms_median": round(1000 * float(np.median(lat)), 2),
    }


def run_dense(model_id, cfg, chunk_text, queries):
    from sentence_transformers import SentenceTransformer

    # float32 explicitly: Qwen3 ships bfloat16 weights, which run far slower on this CPU.
    model = SentenceTransformer(
        model_id, device="cpu", trust_remote_code=False, model_kwargs={"dtype": torch.float32}
    )
    model.max_seq_length = 512
    meta = model_meta(model_id) | {
        "dimensions": model.get_sentence_embedding_dimension(),
        "params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "native_max_position_embeddings": getattr(
            model[0].auto_model.config, "max_position_embeddings", None
        ),
        "benchmark_max_seq_length": 512,
    }
    t0 = time.perf_counter()
    emb = model.encode(
        chunk_text,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    enc_s = time.perf_counter() - t0
    kw = {"prompt_name": cfg["prompt_name"]} if "prompt_name" in cfg else {}
    prefix = cfg.get("query_prefix", "")
    rankings, lat = {}, []
    for qset, qs in queries.items():
        rankings[qset] = []
        for q in qs:
            t = time.perf_counter()
            qv = model.encode(
                [prefix + q["text"]],
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
                **kw,
            )[0]
            lat.append(time.perf_counter() - t)
            rankings[qset].append(np.argsort(-(emb @ qv))[:TOP_CHUNKS].tolist())
    meta |= {
        "encode_seconds": round(enc_s, 1),
        "chunks_per_second": round(len(chunk_text) / enc_s, 2),
        "query_encode_ms_median": round(1000 * float(np.median(lat)), 1),
    }
    del model
    gc.collect()
    return rankings, meta


def run_rerank(model_id, base_rankings, chunk_text, queries):
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(
        model_id,
        device="cpu",
        trust_remote_code=False,
        max_length=512,
        model_kwargs={"dtype": torch.float32},
    )
    meta = model_meta(model_id) | {
        "params_millions": round(sum(p.numel() for p in model.model.parameters()) / 1e6, 1)
    }
    rankings, lat = {}, []
    for qset, qs in queries.items():
        rankings[qset] = []
        for ranking, q in zip(base_rankings[qset], qs, strict=True):
            head = ranking[:RERANK_DEPTH]
            t = time.perf_counter()
            scores = model.predict(
                [(q["text"], chunk_text[i]) for i in head],
                batch_size=RERANK_DEPTH,
                show_progress_bar=False,
            )
            lat.append(time.perf_counter() - t)
            order = [head[j] for j in np.argsort(-np.asarray(scores))]
            rankings[qset].append(order + ranking[RERANK_DEPTH:])
    meta |= {
        "rerank_depth": RERANK_DEPTH,
        "latency_ms_median_per_query": round(1000 * float(np.median(lat)), 1),
        "latency_ms_p90_per_query": round(1000 * float(np.percentile(lat, 90)), 1),
    }
    del model
    gc.collect()
    return rankings, meta


def _load(out_dir: Path) -> dict:
    p = out_dir / "results.json"
    return json.loads(p.read_text("utf-8")) if p.is_file() else {"retrievers": {}, "rerankers": {}}


def _save(out_dir: Path, results: dict) -> None:
    (out_dir / "results.json").write_text(json.dumps(results, indent=1, sort_keys=True), "utf-8")


def _save_rankings(out_dir: Path, name: str, rankings: dict) -> None:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    (out_dir / "rankings").mkdir(exist_ok=True)
    (out_dir / "rankings" / f"{safe}.json").write_text(json.dumps(rankings), "utf-8")


def _load_rankings(out_dir: Path, name: str) -> dict:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    return json.loads((out_dir / "rankings" / f"{safe}.json").read_text("utf-8"))


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="retrieval/reranker benchmark (experiment)")
    ap.add_argument("stage", choices=["bm25", "dense", "rerank"])
    ap.add_argument("--models", nargs="*", help="dense or reranker model ids (default: all)")
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="rerank: evaluate every k-th query so each set has ~limit queries",
    )
    ap.add_argument(
        "--base",
        help="rerank: retriever name whose ranking is reranked "
        "(default: best hybrid). Use the selected embedding's hybrid.",
    )
    args = ap.parse_args(argv)

    s = load_settings()
    out_dir = s.profile_dir / "retrieval_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    registry = json.loads((s.profile_dir / "arxiv_metadata.json").read_text("utf-8"))
    ids = sorted(registry)
    chunk_text, chunk_doc = build_corpus(s.profile_dir / "text", ids)

    def first_words(t: str) -> str:
        return " ".join(t.split()[:150])  # cap long abstracts

    queries = {
        "title": [{"doc": i, "text": registry[i]["title"]} for i in ids],
        "abstract": [{"doc": i, "text": first_words(registry[i]["abstract"])} for i in ids],
    }
    results = _load(out_dir)
    results["corpus"] = {
        "documents": len(set(chunk_doc)),
        "chunks": len(chunk_text),
        "window_words": WINDOW,
        "max_chunks_per_doc": MAX_CHUNKS,
        "queries_per_set": len(ids),
        "rerank_depth": RERANK_DEPTH,
    }
    print(f"corpus: {len(chunk_text)} chunks from {len(set(chunk_doc))} docs", flush=True)

    if args.stage == "bm25":
        r, meta = run_bm25(chunk_text, queries)
        _save_rankings(out_dir, "bm25", r)
        results["retrievers"]["bm25"] = {
            "meta": meta | {"library": "bm25s", "stemmer": "english"},
            "metrics": evaluate(r, queries, chunk_doc),
        }
        print("bm25", results["retrievers"]["bm25"]["metrics"], flush=True)

    elif args.stage == "dense":
        bm25_r = _load_rankings(out_dir, "bm25")
        for model_id in args.models or list(DENSE):
            r, meta = run_dense(model_id, DENSE[model_id], chunk_text, queries)
            _save_rankings(out_dir, model_id, r)
            results["retrievers"][model_id] = {
                "meta": meta,
                "metrics": evaluate(r, queries, chunk_doc),
            }
            hyb = {
                qs: [
                    [int(i) for i in rrf([[str(i) for i in a], [str(i) for i in b]])]
                    for a, b in zip(bm25_r[qs], r[qs], strict=True)
                ]
                for qs in queries
            }
            name = f"hybrid_rrf(bm25+{model_id})"
            _save_rankings(out_dir, name, hyb)
            results["retrievers"][name] = {
                "meta": {"fusion": "RRF k=60"},
                "metrics": evaluate(hyb, queries, chunk_doc),
            }
            print(
                model_id,
                results["retrievers"][model_id]["metrics"],
                "| hybrid",
                results["retrievers"][name]["metrics"],
                flush=True,
            )
            _save(out_dir, results)

    else:  # rerank the best hybrid by mean MRR@10 across both query sets
        hybrids = [k for k in results["retrievers"] if k.startswith("hybrid")]
        best = args.base or max(
            hybrids,
            key=lambda k: sum(v["mrr@10"] for v in results["retrievers"][k]["metrics"].values()),
        )
        results["rerank_base"] = best
        base = _load_rankings(out_dir, best)
        if args.limit:  # deterministic subset: every k-th query, same for all rerankers
            step = max(1, len(ids) // args.limit)
            queries = {qs: v[::step] for qs, v in queries.items()}
            base = {qs: v[::step] for qs, v in base.items()}
        results["rerank_subset"] = {qs: len(v) for qs, v in queries.items()}
        results["rerank_base_metrics_on_subset"] = evaluate(base, queries, chunk_doc)
        for rid in args.models or RERANKERS:
            r, meta = run_rerank(rid, base, chunk_text, queries)
            results["rerankers"][rid] = {
                "meta": meta | {"base": best},
                "metrics": evaluate(r, queries, chunk_doc),
            }
            print(rid, results["rerankers"][rid]["metrics"], flush=True)
            _save(out_dir, results)
    _save(out_dir, results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
