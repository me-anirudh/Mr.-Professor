"""Tests for the pre-registered selection rules in scripts/report_retrieval_benchmark.py."""

from __future__ import annotations

import importlib.util

from rag_papers.config import REPO_ROOT

_spec = importlib.util.spec_from_file_location(
    "report_retrieval_benchmark", REPO_ROOT / "scripts" / "report_retrieval_benchmark.py"
)
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)


def _m(mrr: float) -> dict:
    return {"title": {"mrr@10": mrr}, "abstract": {"mrr@10": mrr}}


def _dense(params, cps, qms, mrr, hyb):
    return (
        {
            "meta": {
                "params_millions": params,
                "dimensions": 384,
                "chunks_per_second": cps,
                "query_encode_ms_median": qms,
            },
            "metrics": _m(mrr),
        },
        {"metrics": _m(hyb)},
    )


def _res(**models) -> dict:
    retr = {"bm25": {"meta": {}, "metrics": _m(0.9)}}
    for name, (d, h) in models.items():
        retr[name] = d
        retr[f"hybrid_rrf(bm25+{name})"] = h
    return {"retrievers": retr}


def test_best_hybrid_wins_when_eligible() -> None:
    res = _res(small=_dense(33, 10, 30, 0.80, 0.90), big=_dense(600, 5, 100, 0.85, 0.95))
    sel, rows = rb.select_embedding(res)
    assert sel == "big"
    assert {r["model"] for r in rows} == {"small", "big"}


def test_too_slow_model_is_disqualified() -> None:
    res = _res(small=_dense(33, 10, 30, 0.80, 0.90), big=_dense(600, 0.5, 100, 0.85, 0.99))
    sel, rows = rb.select_embedding(res)  # 0.5 chunks/s -> > 3 h for the corpus
    assert sel == "small"
    assert not next(r for r in rows if r["model"] == "big")["eligible"]


def test_tie_prefers_smaller_model() -> None:
    res = _res(small=_dense(33, 10, 30, 0.80, 0.948), big=_dense(600, 5, 100, 0.85, 0.950))
    assert rb.select_embedding(res)[0] == "small"


def test_slow_query_latency_disqualifies() -> None:
    res = _res(a=_dense(33, 10, 400, 0.80, 0.99))
    assert rb.select_embedding(res)[0] is None


def _rr(gain_mrr: float, ms: float) -> dict:
    return {
        "meta": {
            "latency_ms_median_per_query": ms,
            "latency_ms_p90_per_query": ms,
            "params_millions": 22,
        },
        "metrics": _m(gain_mrr),
    }


def test_reranker_rules() -> None:
    res = {
        "rerank_base_metrics_on_subset": _m(0.90),
        "rerankers": {
            "fast_small": _rr(0.905, 300),
            "slow_good": _rr(0.95, 5000),
            "ok": _rr(0.93, 900),
        },
    }
    sel, rows = rb.select_reranker(res)
    assert sel == "ok"  # fast_small gain < 0.01; slow_good too slow
    res["rerankers"].pop("ok")
    assert rb.select_reranker(res)[0] is None
